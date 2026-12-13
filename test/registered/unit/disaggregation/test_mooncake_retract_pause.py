"""The two schedulers hold old allocations until Mooncake proves the drain."""

import unittest
from queue import SimpleQueue
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.common.header import TransportId, WireCodec
from sglang.srt.disaggregation.common.negotiation import WireVersion, negotiate_versions
from sglang.srt.disaggregation.mooncake import pause
from sglang.srt.disaggregation.mooncake.wire.v2 import (
    BODIES,
    PAUSE_VERSION,
    PauseMessage,
    PauseStep,
)
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    move,
)

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

PREFILL = ("prefill", 3001)
DECODE = ("decode", 3002)
OLD_ROOM = 11
NEW_ROOM = 12


class _Req:
    def __init__(self):
        self.rid = "request"
        self.bootstrap_room = OLD_ROOM
        self.owner_list = None
        self.kv = SimpleNamespace(holds_kv=True)
        self.cache_request_handle = object()
        self.start_send_idx = 128
        self.origin_input_ids = [0] * 256
        self.to_finish = None
        self.pending_bootstrap = False
        self.inflight_steps = 0
        self.return_logprob = False
        self.resumable_by_rebootstrap = True
        self.session = self.beam_group = None
        self.time_stats = Mock()
        self.disagg_kv_sender = None

    def finished(self):
        return False

    def reset_for_retract(self):
        assert not self.kv.holds_kv
        self.start_send_idx = 0

    def advance_cache_request_handle(self):
        self.cache_request_handle = object()


def _peer(endpoint, other_inbox):
    return SimpleNamespace(
        pause_messages=SimpleQueue(),
        request_status={OLD_ROOM: KVPoll.WaitingForInput},
        waiting_timeout=10,
        bootstrap_timeout=10,
        clear_deferred_abort_state=Mock(),
        send_pause_message=lambda _, step, old, new: other_inbox.put(
            PauseMessage(step, old, new, *endpoint)
        ),
    )


def _scheduler():
    return SimpleNamespace(
        tree_cache=Mock(),
        pause_state=SimpleNamespace(paused=True),
        weight_updater=SimpleNamespace(offload_tags=set()),
        release_prefill_sender=Mock(),
        request_retirer=Mock(),
    )


class TestMooncakeRetractPause(CustomTestCase):
    def test_cancel_after_resume_supersedes_cached_success(self):
        """A delayed RESUME after cancellation must not revive the request."""
        inbox = SimpleQueue()
        manager = _peer(DECODE, inbox)
        scheduler = _scheduler()
        receiver = Mock()
        entry = SimpleNamespace(req=_Req(), kv_receiver=receiver)
        queue = IndexedReqList(ListKind.PD_PREALLOC, req_of=lambda item: item.req)
        scheduler.disagg_decode_prealloc_queue = SimpleNamespace(
            queue=queue, add=lambda req: move([entry], queue)
        )
        decode = pause.DecodeRetractPause(
            SimpleNamespace(scheduler=scheduler, queue=Mock()), manager
        )
        rooms = pause.PauseRooms(OLD_ROOM, NEW_ROOM, PREFILL)
        decode.attempts[OLD_ROOM] = pause.PauseAttempt(entry.req, rooms, parked=True)
        scheduler.pause_state.paused = False
        with patch.object(pause.time, "monotonic") as clock:
            for now, step in (
                (1.0, PauseStep.RESUME),
                (20.0, PauseStep.CANCEL),
                (21.0, PauseStep.RESUME),
            ):
                clock.return_value = now
                manager.pause_messages.put(
                    PauseMessage(step, OLD_ROOM, NEW_ROOM, *PREFILL)
                )
                decode.process()
        self.assertEqual(
            [inbox.get_nowait().step for _ in range(3)],
            [PauseStep.RESUMED, PauseStep.CANCELLED, PauseStep.CANCELLED],
        )
        receiver.abort.assert_called_once()

    def test_resume_after_lost_reply_expires(self):
        """A lost RESUMED reply must not leave prefill retrying forever."""
        inbox = SimpleQueue()
        manager = _peer(PREFILL, inbox)
        scheduler = _scheduler()
        coordinator = pause.PrefillRetractPause(
            SimpleNamespace(scheduler=scheduler, kv_manager=manager)
        )
        req = _Req()
        req.kv.holds_kv = False
        coordinator.attempts[OLD_ROOM] = pause.PauseAttempt(
            req, pause.PauseRooms(OLD_ROOM, NEW_ROOM, DECODE), parked=True
        )
        move([req], coordinator.held)
        with patch.object(pause.time, "monotonic") as clock:
            clock.return_value = 1.0
            coordinator.process()
            clock.return_value = 100.0
            scheduler.pause_state.paused = False
            coordinator.process()
            self.assertEqual(inbox.get_nowait().step, PauseStep.RESUME)
            clock.return_value = 200.0
            coordinator.process()
            self.assertFalse(coordinator.attempts)
            self.assertEqual(inbox.get_nowait().step, PauseStep.CANCEL)

    def test_unreachable_decode_cannot_pin_drained_prefill(self):
        """A missing PARKED reply cannot keep drained sender resources forever."""
        inbox = SimpleQueue()
        manager = _peer(PREFILL, inbox)
        manager.fence_pause_transfer = Mock(return_value=DECODE)
        manager.pause_transfer_drained = Mock(return_value=False)
        manager.retire_pause_fence = Mock()
        scheduler = _scheduler()
        coordinator = pause.PrefillRetractPause(
            SimpleNamespace(scheduler=scheduler, kv_manager=manager)
        )
        req = _Req()
        req.disagg_kv_sender = Mock(kv_mgr=manager)
        with patch.object(pause.time, "monotonic") as clock:
            clock.return_value = 1.0
            coordinator.start(req)
            coordinator.process()
            clock.return_value = 100.0
            coordinator.process()
            self.assertIs(req.owner_list, coordinator.draining)
            scheduler.release_prefill_sender.assert_not_called()
            manager.pause_transfer_drained.return_value = True
            coordinator.process()
            clock.return_value = 200.0
            coordinator.process()
            self.assertFalse(coordinator.attempts)
            scheduler.request_retirer.abort.assert_called_once_with(req)
            while not inbox.empty():
                inbox.get_nowait()
            clock.return_value = 201.0
            coordinator.process()
            self.assertEqual(inbox.get_nowait().step, PauseStep.CANCEL)
            self.assertEqual(inbox.get_nowait().step, PauseStep.DRAINED)

    def test_mixed_version_peers_cannot_negotiate_restart_messages(self):
        versions = {0: (0, 0), 1: (1, 2)}
        old = {0: (0, 0), 1: (1, 1)}
        self.assertEqual(
            negotiate_versions(local=versions, remote=old), WireVersion(1, 1)
        )
        selected = negotiate_versions(local=versions, remote=versions)
        codec = WireCodec(
            transport=TransportId.MOONCAKE, versions=versions, bodies=BODIES
        )
        msg = PauseMessage(PauseStep.DRAINED, OLD_ROOM, NEW_ROOM, *PREFILL)
        self.assertEqual(codec.decode(codec.encode(msg, version=selected)).body, msg)
        with self.assertRaises(ValueError):
            codec.encode(msg, version=WireVersion(1, 1))

    def test_prefill_retries_cancellation_after_returning_parked_resources(self):
        inbox = SimpleQueue()
        manager = _peer(PREFILL, inbox)
        scheduler = _scheduler()
        coordinator = pause.PrefillRetractPause(
            SimpleNamespace(scheduler=scheduler, kv_manager=manager)
        )
        req = _Req()
        req.kv.holds_kv = False
        attempt = pause.PauseAttempt(
            req, pause.PauseRooms(OLD_ROOM, NEW_ROOM, DECODE), parked=True
        )
        coordinator.attempts[OLD_ROOM] = attempt
        move([req], coordinator.held)
        with patch.object(pause.time, "monotonic") as clock:
            clock.return_value = 1.0
            coordinator.abort(SimpleNamespace(matches=lambda rid: rid == req.rid))
            coordinator.process()
            # Simulate losing the first cancellation on its way to decode.
            notice = inbox.get_nowait()
            self.assertEqual(notice.step, PauseStep.CANCEL)
            self.assertFalse(coordinator.attempts)
            clock.return_value = 2.0
            coordinator.process()
            self.assertEqual(inbox.get_nowait(), notice)
            manager.pause_messages.put(
                PauseMessage(PauseStep.CANCELLED, OLD_ROOM, NEW_ROOM, *DECODE)
            )
            clock.return_value = 3.0
            coordinator.process()
            self.assertTrue(inbox.empty())
            self.assertFalse(coordinator.cancelled)
            scheduler.request_retirer.abort.assert_called_once_with(req)

    def test_drain_then_replay_preserves_the_requests_and_generation(self):
        d_inbox = SimpleQueue()
        p = _peer(PREFILL, d_inbox)
        d = _peer(DECODE, p.pause_messages)
        d.pause_messages = d_inbox
        p.fence_pause_transfer = Mock(return_value=DECODE)
        p.pause_transfer_drained = Mock(return_value=False)
        p.retire_pause_fence = Mock()

        src, dst = _Req(), _Req()
        src.disagg_kv_sender = Mock(kv_mgr=p)
        ps, ds = _scheduler(), _scheduler()
        pboot = IndexedReqList(ListKind.PD_BOOTSTRAP)
        dboot = IndexedReqList(ListKind.PD_PREALLOC)
        ps._add_request_to_queue = lambda req, **_: move([req], pboot)
        ds.disagg_decode_prealloc_queue = SimpleNamespace(
            add=lambda req: move([req], dboot), queue=dboot
        )
        prefill = pause.PrefillRetractPause(SimpleNamespace(scheduler=ps, kv_manager=p))
        transfer = SimpleNamespace(
            scheduler=ds,
            tree_cache=ds.tree_cache,
            queue=IndexedReqList(ListKind.PD_RECEIVING, req_of=lambda entry: entry.req),
            metadata_buffers=Mock(),
            req_to_metadata_buffer_idx_allocator=Mock(),
        )
        decode = pause.DecodeRetractPause(transfer, d)
        entry = SimpleNamespace(
            req=dst,
            kv_receiver=Mock(
                wire_version=PAUSE_VERSION,
                bootstrap_infos=[{"rank_ip": PREFILL[0], "rank_port": PREFILL[1]}],
                conclude_state=None,
                init_time=1,
            ),
            awaiting_publish=False,
            pending_metadata=None,
            metadata_buffer_index=3,
        )
        move([entry], transfer.queue)
        move([src], IndexedReqList(ListKind.CHUNKED))

        def release(req, *_args, **_kwargs):
            self.assertTrue(req.kv.holds_kv)
            req.kv.holds_kv = False

        with (
            patch.object(pause.secrets, "randbits", return_value=NEW_ROOM),
            patch.object(pause.time, "monotonic") as clock,
            patch.object(pause, "release_kv_cache", side_effect=release),
            patch.object(pause, "kv_storage_of"),
            patch.object(pause, "end_network_transfer"),
        ):
            clock.return_value = 1.0
            prefill.start(src)
            prefill.process()
            decode.process()
            self.assertIs(src.owner_list, prefill.draining)
            self.assertIs(dst.owner_list, decode.draining)
            self.assertTrue(src.kv.holds_kv and dst.kv.holds_kv)

            # Ignore a drain confirmation for the wrong restart attempt.
            d.pause_messages.put(
                PauseMessage(PauseStep.DRAINED, OLD_ROOM, 13, *PREFILL)
            )
            decode.process()
            self.assertTrue(dst.kv.holds_kv)
            transfer.req_to_metadata_buffer_idx_allocator.free.assert_not_called()

            p.pause_transfer_drained.return_value = True
            clock.return_value = 2.0
            prefill.process()
            decode.process()
            prefill.process()
            self.assertIs(src.owner_list, prefill.held)
            self.assertIs(dst.owner_list, decode.held)
            self.assertFalse(src.kv.holds_kv or dst.kv.holds_kv)
            transfer.req_to_metadata_buffer_idx_allocator.free.assert_called_once_with(
                3
            )

            ps.pause_state.paused = False
            clock.return_value = 3.0
            prefill.process()
            ds.pause_state.paused = False
            ds.weight_updater.offload_tags.add("kv_cache")
            decode.process()
            self.assertIs(dst.owner_list, decode.held)
            # Decode is alive but cannot resume until the weights are restored.
            clock.return_value = 30.0
            prefill.process()
            decode.process()
            ds.weight_updater.offload_tags.clear()
            decode.process()
            prefill.process()
            self.assertEqual(list(pboot), [src])
            self.assertEqual(list(dboot), [dst])
            self.assertEqual(src.bootstrap_room, NEW_ROOM)
            self.assertEqual(dst.bootstrap_room, NEW_ROOM)

            d.pause_messages.put(
                PauseMessage(PauseStep.RESUME, OLD_ROOM, NEW_ROOM, *PREFILL)
            )
            decode.process()
            prefill.process()
            self.assertEqual(list(dboot), [dst])
            self.assertFalse(prefill.attempts or decode.attempts)
            ps.request_retirer.abort.assert_not_called()
            ds.request_retirer.abort.assert_not_called()


if __name__ == "__main__":
    unittest.main()
