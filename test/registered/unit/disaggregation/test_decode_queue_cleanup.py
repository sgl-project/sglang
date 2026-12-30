import threading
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
    _AsyncMetadataSender,
    _PendingPublish,
    _resolve_defer_publish,
    _stage_payload_to_host,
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
from sglang.srt.mem_cache.decode_prealloc import DecodePreallocator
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


def _local_flags():
    return patch(
        "sglang.srt.disaggregation.decode.all_reduce_flags",
        side_effect=_local_reduce,
    )


def _transfer_queue(queue):
    transfer = DecodeTransferQueue.__new__(DecodeTransferQueue)
    transfer.queue = queue.transfer_queue.queue
    transfer.gloo_group = object()
    transfer.scheduler = queue.scheduler
    return transfer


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
        assert req.rid not in self.holds, f"double hold_receive_rows for {req.rid}"
        self.holds[req.rid] = (token_start, token_end, signal)

    def end_receive_hold(self, req):
        self.holds.pop(req.rid, None)
        self.ended.append(req.rid)

    def wire_entries(self):
        return ()

    def set_network_waiter(self, waiter):
        self.network_waiter = waiter

    def record_network_transfer(self, req, *, pages, page_size, states, writes, peer):
        self.recorded.append((req.rid, self.owner, list(np.asarray(pages))))


def _defer_publish(
    *,
    device="xpu",
    flag=True,
    war_barrier=True,
    overlap=True,
    hisparse=False,
    staging=False,
    available=True,
):
    decode = "sglang.srt.disaggregation.decode"
    with (
        envs.SGLANG_ENABLE_DISAGG_DECODE_DEFERRED_PUBLISH.override(flag),
        patch(f"{decode}.get_device", return_value=SimpleNamespace(device=device)),
        patch(
            f"{decode}.get_schedule",
            return_value=SimpleNamespace(launches_before_result=overlap),
        ),
        patch(f"{decode}.is_war_barrier_enabled", return_value=war_barrier),
    ):
        return bool(
            _resolve_defer_publish(
                enable_hisparse=hisparse,
                enable_staging=staging,
                device_available=available,
            )
        )


class TestDeferredPublishGate(CustomTestCase):
    """XPU takes the deferred publish only with both the flag and the WAR barrier,
    which is on by default only on CUDA; the flag defaults to on, so the XPU e2e
    classes cannot tell whether it is still read."""

    def test_xpu_needs_the_flag_and_the_war_barrier(self):
        self.assertTrue(_defer_publish())
        self.assertFalse(_defer_publish(flag=False))
        self.assertFalse(_defer_publish(war_barrier=False))

    def test_cuda_keeps_the_path(self):
        self.assertTrue(_defer_publish(device="cuda"))

    def test_any_blocker_keeps_the_publish_inline(self):
        for blocker in (
            {"overlap": False},
            {"hisparse": True},
            {"staging": True},
            {"available": False},
            {"device": "npu"},
            {"device": "cpu"},
        ):
            with self.subTest(**blocker):
                self.assertFalse(_defer_publish(**blocker))


def _patch_decode_queue_env(test: unittest.TestCase) -> None:
    """Publish a dummy server config and route kv_storage_of to
    ``test.storage``, which a test may replace."""
    reset_context()
    test.addCleanup(reset_context)
    publish(ServerArgs(model_path="dummy"), role="tokenizer")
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
    queue._num_published_destinations = 0
    queue._defer_publish = True
    queue._pending_publish = []
    queue._publish_stream = MagicMock()
    queue._device_module = MagicMock()
    queue._resolve_pending_reqs = MagicMock()
    queue._update_handshake_waiters = MagicMock()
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
        pools_share_memory=False,
        available_size=lambda: 1000,
        sub_pool_roles=lambda: ("full", (), None),
        prealloc_fits=MagicMock(return_value=True),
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
        dispatch_send_metadata=lambda entry, args, kwargs: (
            entry.kv_receiver.send_metadata(*args, **kwargs)
        ),
    )
    queue.tree_cache = MagicMock()
    queue.tree_cache.full_evictable_size.return_value = 0
    queue.scheduler = MagicMock(
        enable_priority_scheduling=False,
        enable_hisparse=False,
        enable_lora=False,
        enable_decode_hicache=False,
    )
    queue.scheduler.running_batch.reqs = []
    queue.preallocator = DecodePreallocator(
        queue.req_to_token_pool,
        queue.token_to_kv_pool_allocator,
        0,
        tree_cache=queue.tree_cache,
        bind_window_tails=False,
    )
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


def _metadata_transfer_queue(queue):
    metadata_allocator = queue.req_to_metadata_buffer_idx_allocator
    with patch(
        "sglang.srt.disaggregation.decode.get_parallel",
        return_value=SimpleNamespace(
            attn_tp_group=SimpleNamespace(cpu_group=queue.gloo_group), tp_rank=0
        ),
    ):
        transfer = DecodeTransferQueue(
            req_to_metadata_buffer_idx_allocator=metadata_allocator,
            metadata_buffers=MagicMock(),
            scheduler=queue.scheduler,
            request_retirer=leaving_retirer(),
            tree_cache=queue.tree_cache,
        )
    transfer.queue = queue.transfer_queue.queue
    transfer.gloo_group = queue.gloo_group
    transfer.scheduler = queue.scheduler
    transfer.enable_staging = queue.transfer_queue.enable_staging
    queue.scheduler.disagg_decode_prealloc_queue = queue
    return transfer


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

    def test_prebuilt_reserve_cannot_discount_a_shared_request(self):
        """A negative prebuilt reserve could admit a request larger than the pool."""
        from sglang.test.unified_allocator_fixtures import build_swa_pool, largest_take

        item = _decode_req(_PollingReceiver())
        queue = _deferring_queue([item])
        allocator = build_swa_pool()
        queue.token_to_kv_pool_allocator = allocator
        queue.preallocator = DecodePreallocator(
            queue.req_to_token_pool,
            queue.token_to_kv_pool_allocator,
            -2,
            tree_cache=queue.tree_cache,
            bind_window_tails=False,
        )
        queue.scheduler.last_batch = SimpleNamespace(
            reqs=[object()], forward_mode=SimpleNamespace(is_prebuilt=lambda: True)
        )
        queue.tree_cache.window_evictable_size.return_value = 0
        queue.preallocator.storage = lambda: self.storage
        self.storage.retained_window_lengths = lambda: {
            allocator.target_window_pool(): 8
        }

        # Five input tokens and four requested output tokens.
        held = allocator.alloc(largest_take(allocator) - 8)
        dst = queue.transfer_queue.queue
        self.assertEqual(queue.move_preallocated(dst), ([], []))
        self.assertEqual(list(queue.queue.items()), [item])
        self.assertIsNone(item.req.kv.req_pool_idx)

        allocator.free(held[-1:])
        self.assertEqual(queue.move_preallocated(dst), ([item], []))
        self.assertEqual(list(dst.items()), [item])

    def test_rebootstrap_respects_pending_restore(self):
        from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator

        first = _decode_req(_PollingReceiver())
        retry = _decode_req(_PollingReceiver())
        first.req.lock = object()
        retry.req.rid = "retry"
        retry.is_rebootstrap = True
        queue = _deferring_queue([first, retry])
        queue.scheduler.enable_decode_hicache = True
        queue.scheduler.tp_worker.is_hybrid_swa = False
        queue.token_to_kv_pool_allocator = TokenToKVPoolAllocator(
            12, torch.bfloat16, "cpu", None, False
        )
        queue.preallocator = DecodePreallocator(
            queue.req_to_token_pool,
            queue.token_to_kv_pool_allocator,
            2,
            tree_cache=queue.tree_cache,
            bind_window_tails=False,
        )
        queue.tree_cache.evictable_size.return_value = 0
        queue._match_prefix_and_lock = MagicMock(
            return_value=DecodePrefixMatch(torch.arange(1), 2, 0, None)
        )

        # The retry needs nine tokens beside two decode and two restore tokens.
        dst = queue.transfer_queue.queue
        with get_disagg().override(disaggregation_decode_enable_radix_cache=True):
            self.assertEqual(queue.move_preallocated(dst), ([first], []))
            self.assertEqual(list(queue.queue.items()), [retry])
            first.hicache_restore_lock = object()
            self.assertEqual(queue.move_preallocated(dst), ([retry], []))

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
        with _local_flags():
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
        with _local_flags():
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
            events = iter((forward_done, readback_done))
            queue.scheduler.device_module = SimpleNamespace(
                Event=lambda: next(events), current_stream=MagicMock()
            )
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
                    "sglang.srt.disaggregation.decode.torch.empty",
                    side_effect=pinned_empty,
                ),
                patch.object(torch.Tensor, "copy_", copy),
            ):
                queue.move_preallocated(queue.transfer_queue.queue)
            if master and staging:
                # The readback is fenced after the in-flight forward.
                wait_event = queue.scheduler.device_module.current_stream()
                wait_event.wait_event.assert_called_once_with(forward_done)
            transfer = _transfer_queue(queue)
            with _local_flags():
                transfer.publish_pending_metadata()
                receiver.send_metadata.assert_not_called()
                forward_done.query.return_value = True
                transfer.publish_pending_metadata()
                self.assertEqual(receiver.send_metadata.call_count, int(not master))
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
        transfer = _metadata_transfer_queue(queue)
        with _local_flags():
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
        with _local_flags():
            queue.publish_pending_destinations()
        self.assertEqual(self.storage.holds, {})
        self.assertEqual(self.storage.ended, ["deferred"])

    def test_deferred_publish_holds_rows_through_nonblocking_readback(self):
        receiver = _PollingReceiver()
        entry = _decode_req(receiver)
        entry.req.bootstrap_room, entry.req.bootstrap_host = 17, "127.0.0.1"
        queue = _deferring_queue([entry])
        transfer = _metadata_transfer_queue(queue)
        queue.move_preallocated(transfer.queue)

        readback_done = MagicMock()
        readback_done.query.return_value = False
        empty = torch.empty
        with (
            envs.SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.override(True),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(
                queue.scheduler.device_module, "Event", return_value=readback_done
            ),
            patch.object(
                torch,
                "empty",
                side_effect=lambda shape, *, dtype, pin_memory: empty(
                    shape, dtype=dtype
                ),
            ),
            patch(
                "sglang.srt.disaggregation.decode.all_reduce_flags",
                side_effect=_local_reduce,
            ),
        ):
            queue.publish_pending_destinations()
            self.assertEqual(self.storage.holds[entry.req.rid], (0, 5, readback_done))
            transfer.publish_pending_metadata()
            receiver.send_metadata.assert_not_called()
            self.assertIn(entry.req.rid, self.storage.holds)
            self.assertEqual(self.storage.recorded, [])

            readback_done.query.return_value = True
            transfer.publish_pending_metadata()
            transfer.publish_pending_metadata()

        self.assertEqual(self.storage.holds, {})
        self.assertEqual(
            self.storage.recorded, [(entry.req.rid, "full", [8, 9, 10, 11, 12])]
        )
        receiver.send_metadata.assert_called_once()
        self.assertEqual(
            receiver.send_metadata.call_args.args[0].tolist(), [8, 9, 10, 11, 12]
        )

    def test_released_receiver_keeps_the_publish_reduction_aligned(self):
        """A pending request the transfer queue released keeps its slot in the
        all-reduced polls, polls as failed and is not published."""
        released = _decode_req(None)
        live = _decode_req(_PollingReceiver())
        queue = _deferring_queue([])
        queue._pending_publish = [self._pending(released), self._pending(live)]
        queue._publish_destination = MagicMock()

        with _local_flags() as reduce:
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
        queue.preallocator.reclaim = MagicMock(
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

        queue.preallocator.reclaim.assert_called_once()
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
                queue.scheduler = SimpleNamespace(
                    running_batch=SimpleNamespace(reqs=[]),
                    waiting_queue=[],
                    last_batch=None,
                    enable_hisparse=False,
                    tp_worker=SimpleNamespace(is_hybrid_swa=False),
                )
                queue.transfer_queue = SimpleNamespace(
                    queue=decode_queue(ListKind.PD_RECEIVING)
                )
                tree_cache.evictable_size.return_value = 48
                queue.preallocator = DecodePreallocator(
                    queue.req_to_token_pool,
                    queue.token_to_kv_pool_allocator,
                    0,
                    tree_cache=queue.tree_cache,
                    bind_window_tails=False,
                )
                queue._pre_alloc = MagicMock(
                    side_effect=lambda _req: self.assertGreaterEqual(
                        allocator.available_size(), 32
                    )
                )
                with (
                    get_disagg().override(
                        disaggregation_decode_enable_radix_cache=True
                    ),
                    patch(
                        "sglang.srt.mem_cache.decode_prealloc.ensure_mamba_capacity",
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

                queue = _deferring_queue([])
                queue.token_to_kv_pool_allocator = allocator
                queue.scheduler.enable_hisparse = True
                queue.preallocator.hisparse = SimpleNamespace()
                queue.preallocator.allocator = allocator
                budget = queue._admission_budget(credit=None)
                demand = KVDemand(full_tokens=32)
                self.assertEqual(budget.admits(demand), ready)
                shortfall = allocator.reclaim_for_prealloc(None, demand)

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
                    memory = DecodePreallocator(
                        None, SimpleNamespace(page_size=4), 8, bind_window_tails=True
                    )
                    memory.window_tails = lambda length: {"window_16": min(length, 16)}
                    full, windows = memory.required(req)
                finally:
                    override.restore()
                self.assertEqual(full, 12 + 8)
                self.assertEqual(windows, {"window_16": 12 + window_reserved})


def _swa_ctx(stack, shares=False, algo="EAGLE", draft=4):
    from sglang.srt.runtime_context import get_context

    steps = 3 if algo == "EAGLE" else (1 if algo else None)
    kw = dict(disaggregation_mode="decode", page_size=64, max_running_requests=4)
    kw.update(disable_radix_cache=not shares, disaggregation_decode_extra_slots=0)
    kw.update(disaggregation_decode_enable_radix_cache=shares)
    kw.update(speculative_algorithm=algo, speculative_eagle_topk=1 if algo else None)
    kw.update(speculative_num_steps=steps, speculative_num_draft_tokens=draft or None)
    ov = get_context().override_server_args(**kw)
    ov.install()
    stack.callback(ov.restore)


def _swa_env():
    from sglang.srt.disaggregation.decode import CLIP_MAX_NEW_TOKEN, _ReceiveScan
    from sglang.srt.mem_cache.allocator.base import BaseTokenToKVPoolAllocator
    from sglang.srt.mem_cache.decode_prealloc import ReceiveStatus
    from sglang.srt.mem_cache.kv.storage import window_tail_len
    from sglang.srt.utils.common import ceil_align

    NS, nop = SimpleNamespace, lambda *_, **__: None

    class _Alloc(BaseTokenToKVPoolAllocator):
        state, request_allocators, page_size, size = None, (), 64, 200_000
        alloc = free = clear = nop
        window_pool_names = lambda s: ("swa",)
        sub_pool_roles = lambda s: ("full", ("swa",), None)
        full_available_size = owner_available_size = available_size = lambda s: s._full
        window_available_size = lambda s, _n: s._win
        window_capacity_and_available = lambda s, _n: (s.size_swa, s._win)

        def __init__(self, cap):
            self._full, self.size_swa, self._win = 200_000, cap, cap

        def adjust(self, df, dw):
            self._full, self._win = self._full + df, self._win + dw

    class _Q(DecodePreallocQueue):
        def __init__(self):
            pass

    def req(
        rid, prompt=200, alloc=0, prot=0, evict=0, new=32768, committed=0, ret=False
    ):
        kv, out = ReqKvInfo(), ([] if committed else [2] * max(0, alloc - prompt))
        kv.kv_allocated_len, kv.cache_protected_len = alloc, prot
        kv.kv_committed_len = committed
        if evict:
            kv.set_evicted_seqlen("swa", evict)
        r = NS(rid=rid, origin_input_ids=[1] * prompt, kv=kv, output_ids=out)
        r.sampling_params, r.is_retracted, r.lock = NS(max_new_tokens=new), ret, None
        r.finished_reason, r.return_logprob, r.finish_outside_step = None, False, nop
        return r

    def queue(win_cap=4736, window=128, reserved=512, running=(), ev=0, ckpt=0, rep=0):
        alloc = _Alloc(win_cap)
        rp = NS(holds_state_slots=False, available_size=lambda: 16)
        tails = lambda s, *, keep_insert_boundary: {
            "swa": window_tail_len(
                s, window, 64, keep_insert_boundary=keep_insert_boundary
            )
        }
        st = NS(retained_window_lengths=lambda: {"swa": window}, window_tails=tails)
        tree = NS(full_evictable_size=lambda: 0, evictable_size=lambda: 0)
        tree.supports_prefix_sharing, tree.window_evictable_size = (
            lambda: False,
            lambda _: ev,
        )
        tree.window_checkpoint_interval = lambda: ckpt
        tree.window_reprefill_tail_tokens = lambda _=None: rep
        pa = DecodePreallocator(
            rp,
            alloc,
            reserved,
            bind_window_tails=True,
            tree_cache=tree,
            full_counters=True,
        )
        sched = NS(
            running_batch=NS(reqs=list(running)), waiting_queue=[], last_batch=None
        )
        sched.schedule_stream, sched.forward_stream = NS(wait_stream=nop), None
        sched.enable_hisparse = sched.enable_decode_hicache = False
        sched.tp_worker = NS(is_hybrid_swa=True)
        q = _Q()
        q.token_to_kv_pool_allocator, q.req_to_token_pool = alloc, rp
        q.tree_cache, q.scheduler, q.preallocator = tree, sched, pa
        q.num_reserved_decode_tokens, q.max_total_num_tokens = reserved, 200_000
        q.retracted_queue, q.draft_kv_ring, q.corrector_context = [], None, None
        q.request_retirer = NS(retire_unadmitted=nop)
        q.transfer_queue = NS(queue=NS(items=lambda: []))
        q._hicache_pending_restore_tokens = lambda: 0
        pa.storage = q._storage = lambda: st
        return q, alloc

    def admit(q, alloc, r):
        cr = q.preallocator.running_credit(q.scheduler.running_batch.reqs)
        bg = q._admission_budget(credit=cr, extra_reserved_reqs=0)
        fill, af = len(r.origin_input_ids), ceil_align(len(r.origin_input_ids), 64)
        kw = dict(
            allocated=af, resident=0, credit=cr, budget=bg, clip=CLIP_MAX_NEW_TOKEN
        )
        if q.preallocator.admit_receive(r, **kw) is not ReceiveStatus.READY:
            return False
        tail = q.preallocator.window_tails(fill)["swa"]
        alloc.adjust(-af, -ceil_align(tail, 64))
        r.kv.kv_allocated_len = af
        r.kv.set_evicted_seqlen("swa", fill - tail)
        return True

    return req, queue, admit, _ReceiveScan, ReceiveStatus, nop


class TestPdDecodeSwaAdmission(CustomTestCase):
    def test_window_cap_retractable_credit_and_forward_cadence(self):
        from contextlib import ExitStack

        from sglang.srt.mem_cache import allocation_sizing as asz
        from sglang.srt.mem_cache.kv import advance as kva
        from sglang.srt.mem_cache.kv import storage as kvs
        from sglang.srt.mem_cache.kv.alloc import demand as kvd
        from sglang.srt.mem_cache.kv_cache_configurator import compute_swa_request_cap
        from sglang.srt.utils.common import ceil_align

        req, queue, admit, _, status_cls, nop = _swa_env()
        for algo, dr, win in ((None, 0, 128), ("EAGLE", 4, 128), ("DFLASH", 16, 8192)):
            with ExitStack() as s:
                _swa_ctx(s, algo=algo, draft=dr)
                ret = kvd.window_retirement(shares_prefixes=False)
                ck = dict(eviction_interval=ret.eviction_interval)
                ck.update(decode_retire_lag=ret.decode_retire_lag)
                ck["headroom"] = asz.get_spec_decode_headroom(64)
                sk = dict(max_running_requests=4, page_size=64, window=win)
                sk["attn_dp_size"] = 4
                c1 = compute_swa_request_cap(**sk)
                assert kvd.decode_window_cap(win, 64, **ck) <= ceil_align(c1, 64)
        pk = dict(window=0, page_size=64, eviction_interval=128)
        assert kvd.decode_window_peak_tokens(200, 4096, **pk) == 4296

        with ExitStack() as s:
            _swa_ctx(s)
            q, alloc = queue(win_cap=1500)
            for i in range(4):
                r = req(f"r{i}")
                assert admit(q, alloc, r)
                q.scheduler.running_batch.reqs.append(r)
            over = req("over")
            assert not admit(q, alloc, over)
            alloc.adjust(q.scheduler.running_batch.reqs.pop(0).kv.kv_allocated_len, 192)
            assert admit(q, alloc, over)
            lr = req("long", prompt=512, alloc=3520, evict=3264)
            qr, ar = queue(win_cap=448, reserved=0, running=[lr])
            ar.adjust(-3520, -256)
            assert qr.preallocator.running_credit([lr]).windows == {"swa": 256}
            assert not admit(qr, ar, req("inc"))
            qb, ab = queue(win_cap=4608, window=8192, reserved=0)
            big = req("big", prompt=94)
            assert not admit(qb, ab, big) and qb._check_if_req_exceed_kv_capacity(big)
        with ExitStack() as s:
            _swa_ctx(s, shares=True)
            hit = req("hit", 512, 512, 512, 320)
            assert queue(running=[hit], ev=192)[0].preallocator.running_credit(
                [hit]
            ).windows == {"swa": 0}
            qc, ac = queue(win_cap=768, window=512, reserved=0)
            cold = req("cold512", prompt=512, new=512)
            assert not admit(qc, ac, cold) and qc._check_if_req_exceed_kv_capacity(cold)
            qw, aw = queue(win_cap=1088, window=512, reserved=0)
            aw.adjust(-512, -512)
            cr_w = qw.preallocator.running_credit([])
            bg_w = qw._admission_budget(credit=cr_w, extra_reserved_reqs=0)
            assert not admit(qw, aw, req("c512", prompt=512, new=512))
            wkw = dict(allocated=0, resident=512, credit=cr_w, budget=bg_w, clip=32768)
            assert (
                qw.preallocator.admit_receive(req("w512", prompt=512, new=512), **wkw)
                is status_cls.READY
            )

        for shares, ckpt, rep in ((False, 0, 0), (True, 256, 128)):
            with ExitStack() as s:
                _swa_ctx(s, shares=shares)
                ec = s.enter_context
                ec(
                    patch.object(
                        envs.SGLANG_SWA_EVICTION_INTERVAL, "get", return_value=16
                    )
                )
                ec(patch.object(kvd, "windows_retire_by_forward", return_value=True))
                kv = ReqKvInfo()
                kv.req_pool_idx, kv.kv_allocated_len, kv.kv_committed_len = 0, 64, 63
                t0 = kvs.window_tail_len(63, 128, 64, keep_insert_boundary=shares)
                kv.set_evicted_seqlen("swa", 63 - t0)
                sim = SimpleNamespace(kv=kv)
                rp = SimpleNamespace(
                    req_to_token=torch.zeros((1, 4096), dtype=torch.int32)
                )
                rkw = dict(sliding_window_size=128, page_size=64, req_to_token_pool=rp)
                rkw["token_to_kv_pool_allocator"] = SimpleNamespace(
                    page_size=64, free_swa_segment=nop
                )
                rkw.update(supports_prefix_sharing=shares, eviction_interval=1)
                rkw.update(window_sub_pool="swa", reprefill_tail_tokens=rep)
                peak = 64 - kv.get_evicted_seqlen("swa")
                for step in range(160):
                    if step >= 1 and step % 16 == 0:
                        f = kv.kv_committed_len - 1
                        fl = ((f // ckpt) * ckpt - 128) if (ckpt and shares) else None
                        kva.retire_window_rows(sim, f, retain_floor=fl, **rkw)
                    kv.kv_allocated_len = asz.decode_alloc_targets([sim], page_size=64)[
                        1
                    ][0]
                    peak = max(peak, kv.kv_allocated_len - kv.get_evicted_seqlen("swa"))
                    kv.kv_committed_len += 4
                q, alloc = queue(win_cap=peak - 64, ckpt=ckpt, rep=rep)
                prb = req("fwd", prompt=63)
                assert q.preallocator._window_admission_tokens(prb, {})["swa"] >= peak
                assert not admit(q, alloc, prb)

    def test_short_peaks_lazy_scan_resume_deferred_and_table_sizing(self):
        from contextlib import ExitStack

        from sglang.srt.disaggregation import decode as dmod
        from sglang.srt.mem_cache.allocation_sizing import get_req_to_token_row_width
        from sglang.srt.mem_cache.kv import sizing as ksz

        NS = SimpleNamespace
        req, queue, admit, scan_cls, status_cls, nop = _swa_env()
        with ExitStack() as s:
            _swa_ctx(s, algo=None, draft=0)
            run = [req(f"r{i}", 32, 64, new=8, committed=32) for i in range(16)]
            q, alloc = queue(win_cap=8192, window=4096, reserved=512, running=run)
            alloc.adjust(-64 * len(run), -64 * len(run))
            peaks, orig_peak = 0, q.preallocator._window_decode_peak_tokens

            def c_peak(*a, **kw):
                nonlocal peaks
                peaks += 1
                return orig_peak(*a, **kw)

            s.enter_context(
                patch.object(q.preallocator, "_window_decode_peak_tokens", c_peak)
            )
            scan = scan_cls(q)
            assert peaks == 0
            for i in range(8):
                inc = req(f"s{i}", prompt=32, new=8)
                assert scan.prepare(inc, will_match=False)
                assert scan.admit(inc, 32, 0) is status_cls.READY
                alloc.adjust(-64, -64)
                inc.kv.kv_allocated_len, inc.kv.kv_committed_len = 64, 32
                scan.record_take(0, req=inc)
            assert peaks == len(run) + 8
            lr = req("lt", prompt=32)
            assert scan.admit(lr, 32, 0) is status_cls.READY
            alloc.adjust(-64, -64)
            lr.kv.kv_allocated_len, lr.kv.kv_committed_len = 64, 32
            lr.kv.set_evicted_seqlen("swa", 8)
            scan.record_take(0, req=lr)
            assert scan.admit(req("lt2", prompt=32), 32, 0) is status_cls.NO_ROOM
            assert peaks == len(run) + 11

            peaks, loads, orig_load = 0, 0, q._decode_load

            def c_load(**kw):
                nonlocal loads
                loads += 1
                return orig_load(**kw)

            def p_alloc(r):
                alloc.adjust(-64, -64)
                r.kv.kv_allocated_len, r.kv.kv_committed_len = 64, 32

            q.retracted_queue = [
                req(f"ret{i}", prompt=32, new=8, ret=True) for i in range(4)
            ]
            with ExitStack() as rs:
                for tgt, fn in (
                    (q, ("_decode_load", c_load)),
                    (q, ("_pre_alloc", p_alloc)),
                    (dmod, ("restore_kv_cache", nop)),
                    (dmod, ("move", nop)),
                ):
                    rs.enter_context(patch.object(tgt, *fn))
                resumed = q.move_resumed([])
            assert all(not r.is_retracted for r in resumed)
            assert (len(resumed), loads, peaks) == (4, 1, len(run) + 8)

            qd, ad = queue(win_cap=2304, window=128, reserved=512)
            xf = NS(req=req("xf", 32, 64, committed=32), host_staged=False)
            qd.transfer_queue = NS(queue=NS(items=lambda: [xf]))
            ad.adjust(-2112, -2112)
            prb = req("p", prompt=32, new=8)
            assert not admit(qd, ad, prb)
            ad.adjust(2048, 2048)
            assert admit(qd, ad, prb)

            qm, _ = queue(running=run[:2])
            qm.preallocator.bind_window_tails = False
            qm.scheduler.waiting_queue = [req("w0"), req("w1")]
            its = [
                NS(req=req("t0"), host_staged=False),
                NS(req=req("th"), host_staged=True),
            ]
            qm.transfer_queue = NS(queue=NS(items=lambda: its))
            mha = qm._decode_load(credit=None, extra_reserved_reqs=2)
            assert (mha.in_flight, mha.active) == ((), 7)

            est = ksz.estimate_default_max_running_requests
            for ctx, ex in ((1 << 20, 0), (1 << 20, 128), (1 << 23, 0), (1 << 23, 32)):
                rw = get_req_to_token_row_width(ctx)
                n = est(1 << 24, ctx, req_to_token_row_width=rw, pre_alloc_rows=ex)
                assert (n + ex + 1) * rw * 4 <= ksz.DEFAULT_REQ_TO_TOKEN_BUDGET_BYTES
            assert (
                est(
                    1 << 30,
                    1 << 30,
                    req_to_token_row_width=(1 << 30) + 64,
                    pre_alloc_rows=128,
                )
                == 1
            )


class TestAsyncMetadataSenderAndStaging(CustomTestCase):
    def test_stage_payload_to_host_preserves_nested_values(self):
        t = torch.arange(12, dtype=torch.int32).reshape(3, 4)[:, ::2]
        empty = torch.empty((0,), dtype=torch.int32)

        def _mk(s, *, dtype, pin_memory=False):
            return torch.zeros(s, dtype=dtype)

        with patch("torch.empty", side_effect=_mk):
            staged = _stage_payload_to_host([t, (empty, None, "raw")])
        self.assertEqual(staged[0].tolist(), t.tolist())
        self.assertEqual((staged[1][0].shape, staged[1][1:]), ((0,), (None, "raw")))

    def test_saturated_sender_falls_back_inline(self):
        """A full worker queue delivers the next payload before the worker drains."""
        started = threading.Event()
        release = threading.Event()
        deliveries = []
        sender = _AsyncMetadataSender(max_pending=1)

        def send_stalled(payload, *, timeout_started):
            started.set()
            if release.wait(5):
                deliveries.append((payload, threading.get_ident()))

        def send_healthy(payload, **kwargs):
            deliveries.append((payload, threading.get_ident()))

        stalled = SimpleNamespace(
            _is_send_cancelled=lambda: False, send_metadata=send_stalled
        )
        healthy = SimpleNamespace(
            _is_send_cancelled=lambda: False, send_metadata=send_healthy
        )
        caller = threading.get_ident()

        try:
            sender.submit(stalled, ("stalled",), {})
            self.assertTrue(started.wait(5))
            sender.submit(healthy, ("healthy",), {})
            self.assertEqual(deliveries, [("healthy", caller)])
        finally:
            release.set()
            sender.close()
        self.assertEqual([payload for payload, _ in deliveries], ["healthy", "stalled"])


if __name__ == "__main__":
    unittest.main()
