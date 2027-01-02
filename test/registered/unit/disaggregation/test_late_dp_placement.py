"""Decode late DP placement (--load-balance-method kv_ready): the controller's
placement book, the decode rank's readiness hand-back, and the deployment gate. The
transport path (no second BOOTSTRAP, Success to the placed rank, late failures) is in
test_prefill_complete_integration.py; the controller routing in
test/registered/unit/managers/test_data_parallel_controller.py."""

import threading
import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import msgspec.structs
import torch

from sglang.srt.arg_groups.pd_disaggregation_hook import handle_pd_disaggregation
from sglang.srt.disaggregation import late_dp_placement
from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.decode import DecodePreallocQueue, DecodeRequest
from sglang.srt.disaggregation.late_dp_placement import (
    DecodeLatePlacement,
    HandedBackRooms,
    LatePlacementBroker,
    maybe_create_decode_late_placement,
)
from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST
from sglang.srt.environ import envs
from sglang.srt.managers import io_struct
from sglang.srt.managers.io_struct import (
    AbortReq,
    DecodePlacementReq,
    SessionParams,
    TokenizedGenerateReqInput,
)
from sglang.srt.managers.load_snapshot import (
    DisaggregationMetrics,
    LoadSnapshot,
    QueueMetrics,
)
from sglang.srt.managers.scheduler_components import request_retirer
from sglang.srt.managers.scheduler_components.request_retirer import RequestRetirer
from sglang.srt.observability.req_time_stats import DPControllerReqTimeStats
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _gen_req(rid="r1", routed_dp_rank=0, prompt_len=3):
    return TokenizedGenerateReqInput(
        rid=rid,
        input_text="",
        input_ids=array("q", [1] * prompt_len),
        input_embeds=None,
        mm_inputs=None,
        token_type_ids=None,
        sampling_params=SamplingParams(),
        return_logprob=False,
        logprob_start_len=-1,
        top_logprobs_num=0,
        token_ids_logprob=None,
        stream=False,
        routed_dp_rank=routed_dp_rank,
        bootstrap_room=7,
    )


def _load(
    rank,
    *,
    running,
    waiting,
    prealloc,
    ts=1.0,
    cap=0,
    prealloc_ready=0,
    kv_capacity=0,
    kv_used=0,
):
    return msgspec.structs.replace(
        LoadSnapshot(dp_rank=rank),
        timestamp=ts,
        num_running_reqs=running,
        num_waiting_reqs=waiting,
        max_running_requests=cap,
        max_total_num_tokens=kv_capacity,
        num_used_tokens=kv_used,
        disaggregation=DisaggregationMetrics(
            mode="decode", decode_prealloc_queue_reqs=prealloc
        ),
        queues=QueueMetrics(
            waiting=0, grammar=0, paused=0, retracted=0, prealloc_ready=prealloc_ready
        ),
    )


def _ready(rid, *, home=0, prefill_dp_rank=None):
    return DecodePlacementReq(
        rid=rid, bootstrap_room=7, home_dp_rank=home, prefill_dp_rank=prefill_dp_rank
    )


class TestLatePlacementBroker(CustomTestCase):
    def test_burst_spreads_by_running_plus_placed_ignoring_unready_rooms(self):
        """Prealloc rooms still wait for readiness and are placed later, so they
        are not load; placements since the last snapshot are."""
        broker = LatePlacementBroker(3)
        broker.update_loads(
            [
                _load(0, running=5, waiting=2, prealloc=2),
                _load(1, running=3, waiting=3, prealloc=3),
                _load(2, running=4, waiting=0, prealloc=0),
            ]
        )
        ranks = []
        for i in range(4):
            broker.remember(_gen_req(rid=f"r{i}"))
            (action,) = broker.on_placement_msg(_ready(f"r{i}"), [0, 1, 2])
            ranks.append(action.rank)
        self.assertEqual(ranks, [1, 1, 2, 0])

    def test_placed_request_reaches_the_wire_marked_and_unrouted(self):
        """The controller sent the request once and holds it with its decoded
        time stats; the placed copy must encode, skip the router's rank and reuse
        the home rank's resolved prefill DP rank."""
        broker = LatePlacementBroker(2)
        req = _gen_req()
        # What dispatching_with_trace leaves.
        req.time_stats = DPControllerReqTimeStats.new_from_obj(None)
        broker.remember(req)
        with patch.object(io_struct, "_USE_PICKLE_IPC", False):
            (action,) = broker.on_placement_msg(_ready("r1", prefill_dp_rank=3), [0, 1])
            sent = io_struct.msgpack_decode(io_struct.msgpack_encode(action.obj))
            stats = io_struct.decode_time_stats(sent.time_stats)
        self.assertIsInstance(stats, DPControllerReqTimeStats)
        self.assertTrue(sent.decode_late_placed)
        self.assertIsNone(sent.routed_dp_rank)
        self.assertEqual(sent.disagg_prefill_dp_rank, 3)

    def test_second_hand_back_of_a_rid_does_not_place_it_twice(self):
        broker = LatePlacementBroker(2)
        broker.remember(_gen_req())
        self.assertEqual(len(broker.on_placement_msg(_ready("r1"), [0, 1])), 1)
        self.assertEqual(broker.on_placement_msg(_ready("r1"), [0, 1]), [])

    def test_late_failure_aborts_the_rid_where_it_was_placed(self):
        broker = LatePlacementBroker(2)
        broker.update_loads([_load(0, running=9, waiting=0, prealloc=0)])
        broker.remember(_gen_req())
        broker.on_placement_msg(_ready("r1"), [0, 1])
        failed = DecodePlacementReq(
            rid="r1", bootstrap_room=7, home_dp_rank=0, failure_reason="boom"
        )
        (action,) = broker.on_placement_msg(failed, [0, 1])
        self.assertEqual(action.rank, 1)
        self.assertEqual((action.obj.rid, action.obj.abort_message), ("r1", "boom"))
        # Handled once; the rid is no longer tracked.
        self.assertEqual(broker.on_placement_msg(failed, [0, 1]), [])

    def test_abort_of_one_rid_spares_a_rid_it_prefixes(self):
        """An abort matches by rid prefix unless told otherwise, so aborting "a-1"
        on the rank that also holds "a-10" must name "a-1" alone."""
        for failed_after_placement in (True, False):
            with self.subTest(failed_after_placement=failed_after_placement):
                broker = LatePlacementBroker(1)
                for rid in ("a-1", "a-10"):
                    broker.remember(_gen_req(rid=rid))
                if failed_after_placement:
                    broker.on_placement_msg(_ready("a-1"), [0])
                    failed = DecodePlacementReq(
                        rid="a-1", bootstrap_room=7, home_dp_rank=0, failure_reason="x"
                    )
                    actions = broker.on_placement_msg(failed, [0])
                else:
                    broker.note_abort(AbortReq(rid="a-1", exact_match=True))
                    actions = broker.on_placement_msg(_ready("a-1"), [0])
                actions += broker.on_placement_msg(_ready("a-10"), [0])
                aborts = [a.obj for a in actions if isinstance(a.obj, AbortReq)]
                aborted = [
                    rid
                    for rid in ("a-1", "a-10")
                    if any(m.matches(rid) for m in aborts)
                ]
                self.assertEqual(aborted, ["a-1"])

    def test_multimodal_request_stays_on_its_home_rank(self):
        """Its features can sit in shared memory the home rank already unlinked, so
        the controller keeps no copy to send elsewhere."""
        broker = LatePlacementBroker(2)
        mm_req = msgspec.structs.replace(_gen_req(), mm_inputs=SimpleNamespace())
        self.assertFalse(late_dp_placement.eligible_for_late_placement(mm_req))
        self.assertTrue(late_dp_placement.eligible_for_late_placement(_gen_req()))
        broker.remember(mm_req)
        self.assertEqual(broker.num_pending(), 0)

    def test_session_request_stays_on_its_home_rank(self):
        """Its history lives there; a request outside a session is still placed."""
        broker = LatePlacementBroker(2)
        turn = msgspec.structs.replace(_gen_req(), session_params=SessionParams(id="s"))
        for req, eligible in ((turn, False), (_gen_req(), True)):
            self.assertEqual(
                late_dp_placement.eligible_for_late_placement(req), eligible
            )
            broker.remember(req)
            self.assertEqual(broker.num_pending(), int(eligible))

    def test_abort_before_placement_follows_the_request_to_its_rank(self):
        """A client abort broadcast while the request moves between ranks misses
        it; the placed rank gets the abort right after the request."""
        broker = LatePlacementBroker(2)
        broker.remember(_gen_req())
        broker.note_abort(AbortReq(rid="r1"))
        actions = broker.on_placement_msg(_ready("r1"), [0, 1])
        self.assertEqual([a.rank for a in actions], [0, 0])
        self.assertIsInstance(actions[0].obj, TokenizedGenerateReqInput)
        self.assertIsInstance(actions[1].obj, AbortReq)
        self.assertEqual(broker.num_pending(), 0)

    def test_expired_entries_leave_from_the_front_and_aborts_skip_placed(self):
        """Entries expire in arrival order, placed or not; a client abort marks only
        requests not placed yet, as the placed rank receives the abort itself."""
        now = [100.0]
        broker = LatePlacementBroker(2)
        with (
            patch.object(
                late_dp_placement, "time", SimpleNamespace(monotonic=lambda: now[0])
            ),
            patch.object(late_dp_placement, "_room_ttl_s", return_value=10.0),
        ):
            for rid in ("r0", "r1", "r2"):  # expire at 110, 111, 112
                broker.remember(_gen_req(rid=rid))
                now[0] += 1.0
            (placed,) = broker.on_placement_msg(_ready("r0"), [0, 1])
            self.assertEqual(placed.obj.rid, "r0")
            now[0] = 111.5
            broker.remember(_gen_req(rid="r3"))
            self.assertEqual(broker.num_pending(), 2)
            broker.note_abort(AbortReq(abort_all=True))
            failed = DecodePlacementReq(
                rid="r0", bootstrap_room=7, home_dp_rank=0, failure_reason="boom"
            )
            self.assertEqual(broker.on_placement_msg(failed, [0, 1]), [])
            req, abort = broker.on_placement_msg(_ready("r2"), [0, 1])
            self.assertEqual((req.obj.rid, abort.obj.rid), ("r2", "r2"))
            self.assertIsInstance(abort.obj, AbortReq)
            self.assertEqual(broker.num_pending(), 1)


class TestKvRoom(CustomTestCase):
    def test_count_placement_skips_ranks_without_kv_room_for_the_prompt(self):
        """A rank with few but long requests can be out of KV; placing there by count
        left the request waiting seconds for memory. Placements since the snapshot use
        up room, and when no rank has room the request goes to the one with the most
        instead of waiting at the controller."""
        broker = LatePlacementBroker(2)
        broker.update_loads(
            [
                _load(
                    0, running=1, waiting=0, prealloc=0, kv_capacity=1000, kv_used=900
                ),
                _load(
                    1, running=3, waiting=0, prealloc=0, kv_capacity=1000, kv_used=200
                ),
            ]
        )
        ranks = []
        for rid, prompt_len in (("big", 300), ("small", 50), ("bigger", 500)):
            broker.remember(_gen_req(rid=rid, prompt_len=prompt_len))
            (action,) = broker.on_placement_msg(_ready(rid), [0, 1])
            ranks.append(action.rank)
        # free after the 2% headroom: rank 0 80, rank 1 780; "big" leaves rank 1 480,
        # "small" leaves rank 0 30, and "bigger" fits neither.
        self.assertEqual(ranks, [1, 0, 1])
        self.assertFalse(broker.has_held())


class TestHoldQueue(CustomTestCase):
    """Late placement against a per-rank cap (a DP group's running slots)."""

    def _full_broker(self):
        broker = LatePlacementBroker(2)
        broker.update_loads(
            [_load(r, running=2, waiting=0, prealloc=0, cap=2) for r in (0, 1)]
        )
        for rid in ("r1", "r2"):
            broker.remember(_gen_req(rid=rid))
            self.assertEqual(broker.on_placement_msg(_ready(rid), [0, 1]), [])
        return broker

    def test_held_requests_take_freed_slots_in_arrival_order(self):
        broker = self._full_broker()
        self.assertEqual(broker.drain([0, 1]), [])
        broker.update_loads([_load(1, running=1, waiting=0, prealloc=0, ts=2.0, cap=2)])
        (first,) = broker.drain([0, 1])
        self.assertEqual((first.rank, first.obj.rid), (1, "r1"))
        broker.update_loads([_load(0, running=1, waiting=0, prealloc=0, ts=2.0, cap=2)])
        (second,) = broker.drain([0, 1])
        self.assertEqual((second.rank, second.obj.rid), (0, "r2"))
        self.assertFalse(broker.has_held())

    def test_placed_request_awaiting_allocation_keeps_its_rank_at_the_cap(self):
        """A request placed on a rank waits in its prealloc queue until KV is allocated;
        counting it as an unready registration put a second request over the cap.
        Registrations still waiting for readiness stay out of the load."""
        for prealloc_ready, expected in ((1, []), (0, [0])):
            broker = LatePlacementBroker(2)
            broker.update_loads(
                [
                    _load(
                        0,
                        running=3,
                        waiting=1,
                        prealloc=1,
                        cap=4,
                        prealloc_ready=prealloc_ready,
                    ),
                    _load(1, running=4, waiting=0, prealloc=0, cap=4),
                ]
            )
            broker.remember(_gen_req())
            actions = broker.on_placement_msg(_ready("r1"), [0, 1])
            self.assertEqual([a.rank for a in actions], expected)
            self.assertEqual(broker.has_held(), not expected)

    def test_request_held_past_its_ttl_is_aborted_not_dropped(self):
        """No decode rank tracks a held request, so dropping it from the book at
        expiry would leave its client waiting forever; it is aborted on a rank."""
        broker = LatePlacementBroker(2)
        broker.update_loads(
            [_load(r, running=2, waiting=0, prealloc=0, cap=2) for r in (0, 1)]
        )
        with patch.object(late_dp_placement, "_room_ttl_s", return_value=-1.0):
            broker.remember(_gen_req(rid="r1"))
        self.assertEqual(broker.on_placement_msg(_ready("r1"), [0, 1]), [])
        broker.remember(_gen_req(rid="r2"))  # prunes the expired entries
        req, abort = broker.drain([0, 1])
        self.assertEqual((req.obj.rid, abort.obj.rid), ("r1", "r1"))
        self.assertIsInstance(abort.obj, AbortReq)
        self.assertEqual(req.rank, abort.rank)
        self.assertFalse(broker.has_held())

    def test_failed_or_aborted_held_request_skips_the_cap_to_abort(self):
        """It only aborts on its rank, which also tells prefill; it must not wait for
        a slot behind requests that will run."""
        broker = self._full_broker()
        failed = DecodePlacementReq(
            rid="r2", bootstrap_room=7, home_dp_rank=0, failure_reason="boom"
        )
        self.assertEqual(broker.on_placement_msg(failed, [0, 1]), [])
        broker.note_abort(AbortReq(rid="r1"))
        actions = broker.drain([0, 1])
        by_rid = {}
        for action in actions:
            by_rid.setdefault(action.obj.rid, []).append(action)
        self.assertEqual(set(by_rid), {"r1", "r2"})
        for rid, reason in (("r1", None), ("r2", "boom")):
            req, abort = by_rid[rid]
            self.assertEqual(req.rank, abort.rank)
            self.assertIsInstance(req.obj, TokenizedGenerateReqInput)
            self.assertEqual(abort.obj.abort_message, reason)
        self.assertEqual(broker.num_pending(), 0)


class TestGroupSender(CustomTestCase):
    def test_only_the_group_leader_messages_the_controller(self):
        """Every attention-TP rank of a group sees readiness and failures for the room;
        one hand-back and one failure forward per request, all ranks keep the tombstone."""
        sent = []
        with (
            patch.object(late_dp_placement, "get_zmq_socket", return_value=MagicMock()),
            patch.object(
                late_dp_placement, "sock_send", side_effect=lambda _s, m: sent.append(m)
            ),
        ):
            ranks = [
                DecodeLatePlacement(address="tcp://x:1", dp_rank=0, is_sender=r == 0)
                for r in range(4)
            ]
            for rank in ranks:
                rank.hand_back(rid="r", room=7, prefill_dp_rank=None)
                self.assertTrue(rank.rooms.note_failure(room=7, reason="boom"))
                rank.forward_failures()
        self.assertEqual(
            [(m.rid, m.failure_reason) for m in sent], [("r", None), ("r", "boom")]
        )


class TestHandedBackRooms(CustomTestCase):
    def _rooms(self, now):
        return (
            HandedBackRooms(),
            patch.object(
                late_dp_placement, "time", SimpleNamespace(monotonic=lambda: now[0])
            ),
            patch.object(late_dp_placement, "_room_ttl_s", return_value=10.0),
        )

    def test_failures_are_taken_once_and_expired_rooms_leave_from_the_front(self):
        now = [100.0]
        rooms, clock, ttl = self._rooms(now)
        with clock, ttl:
            for room in (1, 2, 3):  # expire at 110, 111, 112
                rooms.add(room=room, rid=f"r{room}")
                now[0] += 1.0
            self.assertTrue(rooms.note_failure(room=2, reason="boom"))
            self.assertTrue(rooms.note_failure(room=2, reason="again"))
            self.assertEqual(rooms.take_failures(), [(2, "r2", "boom")])
            self.assertEqual(rooms.take_failures(), [])
            self.assertFalse(rooms.note_failure(room=2, reason="late"))
            now[0] = 110.5
            self.assertEqual(rooms.take_failures(), [])
            self.assertFalse(rooms.note_failure(room=1, reason="late"))
            self.assertTrue(rooms.note_failure(room=3, reason="boom"))
            self.assertEqual(rooms.take_failures(), [(3, "r3", "boom")])

    def test_a_failure_outlives_expiry_unless_the_room_came_back(self):
        now = [100.0]
        rooms, clock, ttl = self._rooms(now)
        with clock, ttl:
            rooms.add(room=1, rid="r1")
            rooms.add(room=2, rid="r2")
            self.assertTrue(rooms.note_failure(room=1, reason="boom"))
            self.assertTrue(rooms.note_failure(room=2, reason="boom"))
            self.assertEqual(rooms.discard(2), "boom")
            now[0] = 200.0
            self.assertEqual(rooms.take_failures(), [(1, "r1", "boom")])
            self.assertFalse(rooms.note_failure(room=1, reason="late"))


class _Queue(list):
    def items(self):
        return list(self)


def _decode_req(*, late_placed=False, rebootstrap=False, fake=False, eligible=True):
    req = MagicMock(
        rid="r",
        decode_late_placed=late_placed,
        decode_late_placement_eligible=eligible,
        bootstrap_host=FAKE_BOOTSTRAP_HOST if fake else "prefill",
    )
    return DecodeRequest(req=req, kv_receiver=MagicMock(), is_rebootstrap=rebootstrap)


class TestDecodeReadinessHandBack(CustomTestCase):
    def _waiters(self, queue, late_placement):
        fake = SimpleNamespace(
            queue=_Queue(queue),
            pp_size=1,
            gloo_group=None,
            late_placement=late_placement,
        )
        with patch(
            "sglang.srt.disaggregation.decode.poll_and_all_reduce",
            return_value=[KVPoll.WaitingForInput] * len(queue),
        ):
            DecodePreallocQueue._update_handshake_waiters(fake)

    def test_readiness_hands_back_only_fresh_unplaced_requests(self):
        """Warmup and health-check requests, and requests not eligible for late
        placement, never reach the controller's book, so handing them back would
        lose them."""
        for enabled in (True, False):
            with self.subTest(enabled=enabled):
                reqs = [
                    _decode_req(),
                    _decode_req(late_placed=True),
                    _decode_req(rebootstrap=True),
                    _decode_req(fake=True),
                    _decode_req(eligible=False),
                ]
                late = DecodeLatePlacement(
                    address="tcp://127.0.0.1:1", dp_rank=0, is_sender=False
                )
                self._waiters(reqs, late if enabled else None)
                self.assertEqual(
                    [(r.ready_to_place, r.waiting_for_input) for r in reqs],
                    [(enabled, not enabled)] + [(False, True)] * 4,
                )

    def test_only_a_placement_skips_bootstrap(self):
        """Prefill bound a placed request's room at readiness. A rebootstrap after a
        retraction registers the room again before prefill recomputes it, so decode
        waits for readiness instead of reserving at once."""
        late = DecodeLatePlacement(
            address="tcp://127.0.0.1:1", dp_rank=0, is_sender=False
        )
        for placed, rebootstrap, skips in (
            (True, False, True),
            (True, True, False),
            (False, False, False),
            (False, True, False),
        ):
            with self.subTest(placed=placed, rebootstrap=rebootstrap):
                req = SimpleNamespace(decode_late_placed=placed)
                self.assertEqual(
                    late.skips_bootstrap(req, is_rebootstrap=rebootstrap), skips
                )

    def test_hand_back_releases_locally_without_device_work(self):
        """No ABORT reaches prefill (the room stays bound for the placed rank),
        the request owes no output here, and the hook does no device work."""
        decode_req = _decode_req()
        decode_req.req.bootstrap_room = 7
        decode_req.req.disagg_prefill_dp_rank = 1
        receiver = decode_req.kv_receiver
        fake = SimpleNamespace(
            late_placement=MagicMock(),
            scheduler=SimpleNamespace(request_retirer=MagicMock()),
            kv_manager=SimpleNamespace(
                failure_lock=threading.Lock(), failure_records={}
            ),
        )

        def clear():
            # The tombstone exists before the room is cleared here.
            self.assertTrue(receiver.abort_notified)
            fake.late_placement.hand_back.assert_called_once()

        receiver.clear.side_effect = clear
        with (
            patch("torch.cuda.synchronize", side_effect=AssertionError("sync")),
            patch.object(torch.Tensor, "item", side_effect=AssertionError("item")),
        ):
            DecodePreallocQueue._hand_back(fake, decode_req)
        receiver.clear.assert_called_once()
        self.assertIsNone(decode_req.kv_receiver)
        fake.scheduler.request_retirer.hand_off.assert_called_once_with(decode_req.req)
        fake.late_placement.hand_back.assert_called_once_with(
            rid="r", room=7, prefill_dp_rank=1
        )


class TestHandBackFailures(CustomTestCase):
    """A prefill failure that races the hand-back is forwarded, not dropped."""

    def _late(self):
        return DecodeLatePlacement(
            address="tcp://127.0.0.1:1", dp_rank=0, is_sender=False
        )

    def test_failure_recorded_before_the_room_is_cleared_goes_with_it(self):
        late = self._late()
        decode_req = _decode_req()
        decode_req.req.bootstrap_room = 7
        fake = SimpleNamespace(
            late_placement=late,
            scheduler=SimpleNamespace(request_retirer=MagicMock()),
            kv_manager=SimpleNamespace(
                failure_lock=threading.Lock(), failure_records={7: "boom"}
            ),
        )
        DecodePreallocQueue._hand_back(fake, decode_req)
        self.assertEqual(late.rooms.take_failures(), [(7, "r", "boom")])
        self.assertEqual(fake.kv_manager.failure_records, {})

    def test_failure_held_while_away_fails_the_receiver_placed_here(self):
        late = self._late()
        late.rooms.add(room=7, rid="r")
        self.assertTrue(late.rooms.note_failure(room=7, reason="boom"))
        decode_req = _decode_req(late_placed=True)
        decode_req.req.bootstrap_room = 7
        fake = SimpleNamespace(late_placement=late, kv_manager=MagicMock())
        with patch(
            "sglang.srt.disaggregation.decode.defers_decode_allocation",
            return_value=False,
        ):
            DecodePreallocQueue._init_receiver(fake, decode_req, 0)
        decode_req.kv_receiver.init.assert_called_once_with(0, skip_bootstrap=True)
        fake.kv_manager.record_failure.assert_called_once_with(7, "boom")
        fake.kv_manager.update_status.assert_called_once_with(7, KVPoll.Failed)
        self.assertEqual(late.rooms.take_failures(), [])


class TestHandOff(CustomTestCase):
    def test_hand_off_owes_no_output_here_and_holds_no_kv(self):
        retirer = RequestRetirer(
            tree_cache=MagicMock(),
            beam_coordinator=MagicMock(),
            hisparse_coordinator=None,
            uocr_runtime=None,
            sampling_params_pool=MagicMock(),
            send_abort_output=MagicMock(),
            stream_output=MagicMock(),
        )
        req = SimpleNamespace(
            rid="r",
            exit_via=None,
            send_via=None,
            kv=SimpleNamespace(holds_kv=False, holds_mamba=False),
        )
        with (
            envs.SGLANG_ENABLE_RUNNING_REQS_CHECK.override(True),
            patch.object(request_retirer, "_leave_owner_list") as leave,
        ):
            retirer.hand_off(req)
            self.assertEqual((req.exit_via, req.send_via), ("hand_off", "hand_off"))
            leave.assert_called_once_with(req)
            retirer.sampling_params_pool.release.assert_called_once_with(req)
            req.kv.holds_kv, req.exit_via, req.send_via = True, None, None
            with self.assertRaises(AssertionError):
                retirer.hand_off(req)


class TestDeploymentGate(CustomTestCase):
    def _validate(self, **overrides):
        kwargs = dict(
            model_path="dummy",
            disaggregation_mode="decode",
            disaggregation_decode_allocation_policy="just_in_time",
            disaggregation_transfer_backend="mooncake",
            tp_size=8,
            attn_dp_size=8,
            load_balance_method="kv_ready",
        )
        kwargs.update(overrides)
        args = ServerArgs(**kwargs)
        handle_pd_disaggregation(args)
        return args

    def test_accepts_every_supported_allocation_policy(self):
        for policy in ("just_in_time", "prefill_start", "prefill_complete"):
            with self.subTest(policy=policy):
                args = self._validate(disaggregation_decode_allocation_policy=policy)
                self.assertEqual(args.load_balance_method, "kv_ready")

    def test_rejects_an_unsupported_deployment_at_startup(self):
        for override in (
            dict(disaggregation_decode_allocation_policy="early"),
            dict(disaggregation_decode_enable_radix_cache=True),
            dict(enable_priority_scheduling=True),
            dict(disaggregation_transfer_backend="nixl"),
            dict(attn_dp_size=1),
            dict(disaggregation_mode="prefill"),
            dict(elastic_ep_backend="mooncake"),
        ):
            with self.subTest(**override):
                with self.assertRaisesRegex(
                    ValueError, "--load-balance-method kv_ready needs"
                ):
                    self._validate(**override)

    def test_other_load_balance_method_builds_nothing(self):
        with patch.object(
            late_dp_placement,
            "get_parallel",
            return_value=SimpleNamespace(load_balance_method="total_requests"),
        ):
            self.assertIsNone(maybe_create_decode_late_placement("tcp://127.0.0.1:1"))


if __name__ == "__main__":
    unittest.main()
