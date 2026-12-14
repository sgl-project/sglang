"""Late decode-rank binding (SGLANG_DISAGG_DECODE_LATE_RANK_BIND): the rule,
the room hand-over between two decode ranks, and both ends of the question a
rank asks the DP controller when a prefill completes."""

import os
import threading
import unittest
from collections import defaultdict, deque
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import msgspec

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.common.bootstrap import DeferredBootstrap
from sglang.srt.disaggregation.common.conn import (
    CommonKVManager,
    CommonKVReceiver,
    PrefillServerInfo,
)
from sglang.srt.disaggregation.common.header import (
    MsgType,
    TransportId,
    WireCodec,
    peek_msg_type,
)
from sglang.srt.disaggregation.common.messages import BootstrapRebind
from sglang.srt.disaggregation.common.negotiation import (
    LEGACY_WIRE,
    WireVersion,
    negotiate_versions,
)
from sglang.srt.disaggregation.decode import DecodePreallocQueue, DecodeRequest
from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST, DisaggregationMode
from sglang.srt.disaggregation.mooncake.conn import (
    MooncakeKVManager,
    MooncakeKVReceiver,
    MooncakeKVSender,
)
from sglang.srt.disaggregation.mooncake.wire import v1 as mooncake_v1
from sglang.srt.disaggregation.mooncake.wire import v2 as mooncake_v2
from sglang.srt.environ import envs
from sglang.srt.managers import io_struct
from sglang.srt.managers.data_parallel_controller import (
    DataParallelController,
    DPBudget,
    LoadBalanceMethod,
    WorkerPortHandshake,
)
from sglang.srt.managers.decode_rank_binder import (
    PARKED_TTL_MARGIN_S,
    DecodeRankBinder,
    home_rank_reason,
    keeps_home_rank,
    late_rank_bind_enabled,
)
from sglang.srt.managers.io_struct import (
    AbortReq,
    DecodeRankBindOutput,
    DecodeRankBindReq,
)
from sglang.srt.managers.load_snapshot import LoadSnapshot, ZmqShmLoadSnapshotReader
from sglang.srt.managers.scheduler_components.request_list import ListKind, move
from sglang.srt.managers.scheduler_components.request_receiver import (
    SchedulerRequestReceiver,
)
from sglang.srt.runtime_context import get_context, publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import (
    FakeReq,
    decode_queue,
    release_only_retirer,
)
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

HV1_TV2 = WireVersion(header_ver=1, transport_ver=2)


def _load(rank, bound=0, applied=0, tokens=0, capacity=0, ts=1.0, bound_tokens=0):
    return LoadSnapshot(
        dp_rank=rank,
        timestamp=ts,
        num_decode_bound_reqs=bound,
        num_late_bound_reqs=applied,
        num_decode_bound_tokens=bound_tokens,
        num_used_tokens=tokens,
        # Prompts still waiting for their prefill must not count against a rank.
        num_total_tokens=tokens + 10**9,
        max_total_num_tokens=capacity,
    )


def _binder(bounds, **kwargs):
    binder = DecodeRankBinder(len(bounds), **kwargs)
    binder.update([_load(r, bound=b) for r, b in enumerate(bounds)], now=0.0)
    return binder


class TestRule(CustomTestCase):
    def test_moves_to_the_least_bound_rank(self):
        binder = _binder([9, 4, 7, 2])
        self.assertEqual(binder.choose(0, range(4)), 3)

    def test_home_wins_a_tie_and_any_load_within_the_slack(self):
        binder = _binder([2, 2, 5, 2])
        self.assertEqual(binder.choose(0, range(4)), 0)
        self.assertEqual(binder.choose(3, range(4)), 3)
        slack = _binder([4, 2, 5, 3], stay_slack=2)
        self.assertEqual(slack.choose(0, range(4)), 0)
        self.assertEqual(slack.choose(2, range(4)), 1)

    def test_inactive_ranks_are_not_targets(self):
        binder = _binder([9, 0, 7, 3])
        self.assertEqual(binder.choose(0, [0, 2, 3]), 3)

    def test_ties_between_targets_go_to_the_rank_with_fewer_tokens(self):
        binder = DecodeRankBinder(3)
        binder.update(
            [
                _load(0, bound=8, tokens=10),
                _load(1, bound=3, tokens=900),
                _load(2, bound=3, tokens=100),
            ],
            now=0.0,
        )
        self.assertEqual(binder.choose(0, range(3)), 2)

    def test_a_rank_without_room_for_the_prompt_is_skipped(self):
        binder = DecodeRankBinder(3)
        binder.update(
            [
                _load(0, bound=8, tokens=100, capacity=1000),
                _load(1, bound=1, tokens=950, capacity=1000),
                _load(2, bound=4, tokens=100, capacity=1000),
            ],
            now=0.0,
        )
        self.assertEqual(binder.choose(0, range(3), tokens=200), 2)
        self.assertEqual(binder.choose(0, range(3), tokens=10), 1)

    def test_pinned_request_leaves_its_rank_only_at_the_cap(self):
        binder = _binder([15, 2, 3], pin_cap=16)
        self.assertEqual(binder.choose(0, range(3), pinned=True), 0)
        binder = _binder([16, 2, 3], pin_cap=16)
        self.assertEqual(binder.choose(0, range(3), pinned=True), 1)
        binder = _binder([17, 17, 18], pin_cap=16)
        self.assertEqual(binder.choose(0, range(3), pinned=True), 0)


class TestInFlightAccounting(CustomTestCase):
    def req(self, rid, tokens=10, routed=None):
        return SimpleNamespace(
            rid=rid, input_ids=[0] * tokens, routed_dp_rank=routed, time_stats=None
        )

    def test_a_burst_between_load_reports_spreads_over_the_ranks(self):
        binder = _binder([0, 0, 0, 0])
        targets = []
        for i in range(8):
            binder.park(self.req(f"r{i}"), 0, now=0.0)
            targets.append(binder.decide(f"r{i}", 0, range(4), now=0.0)[0])
        self.assertEqual(sorted(targets), [0, 0, 1, 1, 2, 2, 3, 3])
        self.assertEqual([binder.load(r) for r in range(4)], [2, 2, 2, 2])

    def test_a_report_that_includes_a_bind_stops_counting_it_twice(self):
        binder = _binder([0, 0])
        for i in range(3):
            binder.park(self.req(f"r{i}"), 0, now=0.0)
            binder.decide(f"r{i}", 0, [0], now=0.0)
        self.assertEqual(binder.load(0), 3)
        # The rank has taken two of the three binds into its own count.
        binder.update([_load(0, bound=2, applied=2, ts=2.0)], now=0.1)
        self.assertEqual(binder.load(0), 3)
        binder.update([_load(0, bound=3, applied=3, ts=3.0)], now=0.2)
        self.assertEqual(binder.load(0), 3)
        # Two requests finished.
        binder.update([_load(0, bound=1, applied=3, ts=4.0)], now=0.3)
        self.assertEqual(binder.load(0), 1)

    def test_an_unconfirmed_bind_expires(self):
        binder = _binder([0, 0], inflight_ttl=10.0)
        binder.park(self.req("lost"), 0, now=0.0)
        binder.decide("lost", 0, [0], now=0.0)
        binder.update([], now=5.0)
        self.assertEqual(binder.load(0), 1)
        binder.update([], now=11.0)
        self.assertEqual(binder.load(0), 0)
        # A late confirmation of the forgotten bind must not go negative.
        binder.update([_load(0, bound=1, applied=1, ts=9.0)], now=12.0)
        self.assertEqual(binder.load(0), 1)

    def test_unknown_or_aborted_rid_stays_home(self):
        binder = _binder([9, 0])
        self.assertEqual(binder.decide("never-parked", 0, range(2), now=0.0), (0, None))
        binder.park(self.req("gone"), 0, now=0.0)
        binder.drop("gone")
        self.assertEqual(binder.decide("gone", 0, range(2), now=0.0), (0, None))
        binder.park(self.req("batch-0"), 0, now=0.0)
        binder.drop("batch")
        self.assertEqual(binder.parked, {})

    def test_move_returns_the_parked_request_once(self):
        binder = _binder([9, 0])
        req = self.req("r")
        binder.park(req, 0, now=0.0)
        target, moved = binder.decide("r", 0, range(2), now=0.0)
        self.assertEqual(target, 1)
        self.assertIs(moved, req)
        self.assertEqual(binder.decide("r", 0, range(2), now=0.0), (0, None))

    def test_parked_copies_of_requests_that_never_ask_expire(self):
        binder = DecodeRankBinder(2, parked_ttl=100.0)
        binder.park(self.req("old"), 0, now=0.0)
        binder.park(self.req("new"), 0, now=200.0)
        # Parking sweeps nothing; the controller's loop tick does.
        self.assertEqual(list(binder.parked), ["old", "new"])
        binder.expire(now=200.0)
        self.assertEqual(list(binder.parked), ["new"])
        # Without arrivals the next tick still sweeps.
        binder.expire(now=400.0)
        self.assertEqual(binder.parked, {})

    def test_parked_ttl_follows_the_prefill_waiting_timeout(self):
        with patch.dict("os.environ", {"SGLANG_DISAGGREGATION_WAITING_TIMEOUT": "120"}):
            binder = DecodeRankBinder(2)
        self.assertEqual(binder.parked_ttl, 120 + PARKED_TTL_MARGIN_S)

    def test_abort_drops_every_parked_rid_it_prefixes(self):
        binder = _binder([0, 0])
        for rid in ("job", "job-1", "other"):
            binder.park(self.req(rid), 0, now=0.0)
        binder.drop("job")
        self.assertEqual(list(binder.parked), ["other"])

    def test_release_drops_only_the_copy_of_its_own_attempt(self):
        binder = _binder([0, 0])
        binder.park(SimpleNamespace(rid="a", bootstrap_room=5), 0)
        binder.release("a", room=6)
        self.assertIn("a", binder.parked)
        binder.release("a", room=5)
        binder.release("gone", room=5)
        self.assertEqual(binder.parked, {})
        # Nothing was decided: no bind in flight, no counter moves.
        self.assertEqual(binder.sent, [0, 0])
        self.assertEqual(binder.num_unknown + binder.num_stay, 0)

    def test_a_question_takes_only_the_copy_of_its_own_attempt(self):
        binder = _binder([9, 0])
        retry = SimpleNamespace(
            rid="r", bootstrap_room=22, input_ids=[0], routed_dp_rank=None
        )
        binder.park(retry, 0, now=0.0)
        # The earlier attempt's question (room 11) keeps home and leaves the
        # retry's copy parked.
        self.assertEqual(binder.decide("r", 0, range(2), room=11, now=0.0), (0, None))
        self.assertIn("r", binder.parked)
        self.assertEqual(binder.decide("r", 0, range(2), room=22, now=0.0), (1, retry))


class TestTokenWeighted(CustomTestCase):
    """SGLANG_DISAGG_DECODE_LATE_RANK_BIND_TOKEN_UNIT: requests + tokens / unit."""

    def req(self, rid, tokens):
        return SimpleNamespace(
            rid=rid, input_ids=[0] * tokens, routed_dp_rank=None, time_stats=None
        )

    def binder(self, loads, **kwargs):
        binder = DecodeRankBinder(len(loads), **kwargs)
        binder.update(
            [
                _load(r, bound=b, bound_tokens=t, tokens=t)
                for r, (b, t) in enumerate(loads)
            ],
            now=0.0,
        )
        return binder

    # Rank 1 has the fewest requests but holds long contexts.
    LOADS = [(4, 400), (2, 2000), (3, 300)]

    def test_off_by_default_the_rule_counts_requests_only(self):
        binder = self.binder(self.LOADS)
        self.assertEqual(binder.token_unit, 0)
        self.assertEqual(binder.choose(0, range(3), tokens=100), 1)
        self.assertNotIn("token_overrides", binder.counters())

    def test_a_rank_holding_long_contexts_is_not_the_lightest(self):
        binder = self.binder(self.LOADS, token_unit=100)
        # Scores 4 + 5, 2 + 21, 3 + 4.
        self.assertEqual(binder.choose(0, range(3), tokens=100), 2)
        self.assertEqual(binder.counters()["token_overrides"], 1)

    def test_home_stays_when_its_score_is_least(self):
        binder = self.binder([(2, 1000), (5, 100)], token_unit=100)
        self.assertEqual(binder._choose(1, range(2), tokens=100), (1, "load"))
        self.assertEqual(binder.counters()["token_overrides"], 1)

    def test_a_rank_without_room_is_still_skipped(self):
        binder = DecodeRankBinder(3, token_unit=100)
        binder.update(
            [
                _load(0, bound=8, tokens=900, bound_tokens=900, capacity=1000),
                _load(1, bound=1, tokens=950, bound_tokens=950, capacity=1000),
                _load(2, bound=6, tokens=600, bound_tokens=600, capacity=1000),
            ],
            now=0.0,
        )
        # Scores 8 + 11, 1 + 11.5, 6 + 8: rank 1 is least but has no room.
        self.assertEqual(binder._choose(0, range(3), tokens=200), (2, ""))
        binder.update(
            [_load(2, bound=6, tokens=900, bound_tokens=900, capacity=1000, ts=2.0)],
            now=0.1,
        )
        self.assertEqual(binder._choose(0, range(3), tokens=200), (0, "nofit"))

    def test_pinned_requests_keep_the_request_count_rule(self):
        binder = self.binder([(15, 10), (2, 5000)], token_unit=100, pin_cap=16)
        self.assertEqual(binder.choose(0, range(2), pinned=True), 0)
        binder.update([_load(0, bound=16, tokens=10, bound_tokens=10, ts=2.0)], now=0.1)
        self.assertEqual(binder.choose(0, range(2), pinned=True), 1)
        self.assertEqual(binder.counters()["token_overrides"], 0)

    def test_binds_not_yet_reported_count_with_their_prompts(self):
        binder = self.binder([(0, 0)] * 4, token_unit=100)
        binder.park(self.req("long", 800), 0, now=0.0)
        self.assertEqual(binder.decide("long", 0, range(4), now=0.0)[0], 0)
        self.assertEqual(binder.token_load(0), 800)
        targets = []
        for i in range(6):
            binder.park(self.req(f"r{i}", 1), 0, now=0.0)
            targets.append(binder.decide(f"r{i}", 0, range(4), now=0.0)[0])
        # Requests alone would spread them 2/2/2/1 from home 0.
        self.assertEqual(targets, [1, 2, 3, 1, 2, 3])
        self.assertEqual([binder.load(r) for r in range(4)], [1, 2, 2, 2])
        self.assertEqual([binder.token_load(r) for r in range(4)], [800, 2, 2, 2])

    def test_a_report_takes_over_the_tokens_of_the_binds_it_includes(self):
        binder = self.binder([(0, 0), (0, 0)], token_unit=100)
        for rid, tokens in (("a", 300), ("b", 500)):
            binder.park(self.req(rid, tokens), 0, now=0.0)
            binder.decide(rid, 0, [0], now=0.0)
        self.assertEqual(binder.token_load(0), 800)
        # The first bind is in the report (its prompt waits for memory).
        binder.update([_load(0, bound=1, applied=1, bound_tokens=300, ts=2.0)], now=0.1)
        self.assertEqual(binder.token_load(0), 800)
        self.assertEqual(list(binder._unconfirmed_tokens[0]), [500])
        binder.update([_load(0, bound=2, applied=2, bound_tokens=820, ts=3.0)], now=0.2)
        self.assertEqual(binder.token_load(0), 820)
        # Both finished.
        binder.update([_load(0, bound=0, applied=2, bound_tokens=0, ts=4.0)], now=0.3)
        self.assertEqual(binder.token_load(0), 0)

    def test_an_expired_bind_takes_its_tokens_with_it(self):
        binder = self.binder([(0, 0), (0, 0)], token_unit=100, inflight_ttl=10.0)
        binder.park(self.req("lost", 500), 0, now=0.0)
        binder.decide("lost", 0, [0], now=0.0)
        binder.update([], now=5.0)
        self.assertEqual(binder.token_load(0), 500)
        binder.update([], now=11.0)
        self.assertEqual((binder.load(0), binder.token_load(0)), (0, 0))

    def test_an_unknown_rid_adds_no_tokens(self):
        binder = self.binder([(0, 0), (0, 0)], token_unit=100)
        self.assertEqual(binder.decide("never-parked", 0, range(2), now=0.0), (0, None))
        self.assertEqual((binder.load(0), binder.token_load(0)), (1, 0))

    def test_bound_tokens_stay_out_of_the_public_load_report(self):
        base = msgspec.msgpack.encode(LoadSnapshot(dp_rank=1))
        self.assertEqual(
            msgspec.msgpack.encode(LoadSnapshot(dp_rank=1, num_decode_bound_tokens=0)),
            base,
        )
        self.assertNotIn(
            "num_decode_bound_tokens",
            LoadSnapshot(num_decode_bound_tokens=5).to_dict(),
        )
        self.assertNotIn(
            "num_decode_bound_tokens",
            LoadSnapshot(num_decode_bound_tokens=5).to_dict().get("core", {}),
        )

    def test_the_unit_comes_from_the_environment_and_is_off_by_default(self):
        key = "SGLANG_DISAGG_DECODE_LATE_RANK_BIND_TOKEN_UNIT"
        with patch.dict("os.environ"):
            os.environ.pop(key, None)
            unit = envs.SGLANG_DISAGG_DECODE_LATE_RANK_BIND_TOKEN_UNIT
            self.assertEqual(unit.get(), 0)
            os.environ[key] = "100000"
            self.assertEqual(unit.get(), 100000)


class TestSwitch(CustomTestCase):
    """Which servers bind late."""

    def setUp(self):
        super().setUp()
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")

    def enabled(self, env="1", **args):
        base = dict(
            disaggregation_mode="decode",
            disaggregation_decode_allocation_policy="prefill_complete",
            dp_size=4,
        )
        override = get_context().override_server_args(**{**base, **args})
        override.install()
        try:
            with patch.dict("os.environ", {"SGLANG_DISAGG_DECODE_LATE_RANK_BIND": env}):
                return late_rank_bind_enabled()
        finally:
            override.restore()

    def test_on_for_decode_with_several_ranks_and_late_allocation(self):
        self.assertTrue(self.enabled())

    def test_off_by_default_and_outside_that_layout(self):
        self.assertFalse(self.enabled(env="0"))
        for args in (
            dict(disaggregation_mode="prefill"),
            dict(disaggregation_decode_allocation_policy="early"),
            dict(dp_size=1),
            dict(enable_pd_role_switch=True),
            dict(dcp_size=2),
        ):
            with self.subTest(**args):
                self.assertFalse(self.enabled(**args))

    def test_off_with_a_warning_under_ray_and_off_mooncake(self):
        for args in (
            dict(use_ray=True),
            dict(disaggregation_transfer_backend="nixl"),
        ):
            with (
                self.subTest(**args),
                patch(
                    "sglang.srt.managers.decode_rank_binder.print_warning_once"
                ) as warn,
            ):
                self.assertFalse(self.enabled(**args))
                warn.assert_called_once()


class TestWireVersion(CustomTestCase):
    """The hand-over message is Mooncake's Transport Ver 2."""

    def test_tv2_is_tv1_plus_the_rebind(self):
        tv1 = {t: body for (t, ver), body in mooncake_v1.BODIES.items()}
        tv2 = {t: body for (t, ver), body in mooncake_v2.BODIES.items()}
        self.assertEqual({ver for _, ver in mooncake_v1.BODIES}, {1})
        self.assertEqual({ver for _, ver in mooncake_v2.BODIES}, {2})
        self.assertNotIn(MsgType.BOOTSTRAP_REBIND, tv1)
        self.assertEqual(tv2, {**tv1, MsgType.BOOTSTRAP_REBIND: BootstrapRebind})
        self.assertEqual(
            [f.name for f in msgspec.structs.fields(BootstrapRebind)],
            ["room", "host", "port"],
        )

    def test_a_decode_offers_tv2_only_with_the_switch(self):
        tv1_only, with_tv2 = {0: (0, 0), 1: (1, 1)}, {0: (0, 0), 1: (1, 2)}
        offered = MooncakeKVManager.offered_versions
        gate = "sglang.srt.disaggregation.mooncake.conn.late_rank_bind_enabled"
        with patch(gate, return_value=False):
            self.assertEqual(offered(DisaggregationMode.DECODE), tv1_only)
            self.assertEqual(offered(DisaggregationMode.PREFILL), with_tv2)
        with patch(gate, return_value=True):
            self.assertEqual(offered(DisaggregationMode.DECODE), with_tv2)
        # Against a prefill that predates tv2 the pair stays on tv1.
        self.assertEqual(
            negotiate_versions(local=with_tv2, remote=tv1_only),
            WireVersion(header_ver=1, transport_ver=1),
        )
        self.assertEqual(negotiate_versions(local=with_tv2, remote=with_tv2), HV1_TV2)


class TestRebindTable(CustomTestCase):
    def setUp(self):
        self.table = DeferredBootstrap(timeout=10)
        self.owner = object()
        self.home = ("decode", 2)
        self.target = ("decode", 3)

    def ready_room(self):
        self.table.open(1, self.owner)
        self.table.register(1, self.home)
        self.assertEqual(self.table.complete(1, self.owner), ([self.home], False))

    def test_rebind_after_readiness_notifies_the_new_endpoint_again(self):
        self.ready_room()
        self.assertEqual(self.table.rebind(1, self.target), ([self.target], False))
        self.assertEqual(self.table.rooms[1].endpoints, [self.target])

    def test_rebind_of_a_failed_room_reports_the_failure(self):
        self.ready_room()
        self.table.fail(1)
        self.assertEqual(self.table.rebind(1, self.target), ([self.target], True))

    def test_rebind_before_readiness_waits_for_it(self):
        self.table.open(1, self.owner)
        self.table.register(1, self.home)
        self.assertIsNone(self.table.rebind(1, self.target))
        self.assertEqual(self.table.complete(1, self.owner), ([self.target], False))

    def test_failure_after_rebind_goes_to_the_new_endpoint(self):
        self.ready_room()
        self.table.rebind(1, self.target)
        self.assertEqual(self.table.fail(1), ([self.target], True))

    def test_rebind_that_beats_the_room_waits_like_a_registration(self):
        self.assertIsNone(self.table.rebind(7, self.target))
        self.table.open(7, self.owner)
        self.assertEqual(self.table.complete(7, self.owner), ([self.target], False))

    def test_rebind_of_a_concluded_room_fails(self):
        self.ready_room()
        self.assertTrue(self.table.conclude(1))
        self.assertEqual(self.table.rebind(1, self.target), ([self.target], True))
        self.assertEqual(self.table.rooms[1].endpoints, [self.home])

    def test_a_room_with_several_decode_endpoints_does_not_move(self):
        self.table.open(1, self.owner)
        self.table.register(1, self.home, fan_in=2)
        self.assertEqual(self.table.rebind(1, self.target), ([self.target], True))
        self.assertEqual(self.table.rooms[1].endpoints, [self.home])


class TestRoomHandOver(CustomTestCase):
    """One prefill manager and two decode ranks over the production message
    handlers; only the sockets are replaced by a queue."""

    def setUp(self):
        super().setUp()
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")
        override = get_context().override_server_args(
            disaggregation_decode_allocation_policy="prefill_complete"
        )
        override.install()
        self.addCleanup(override.restore)
        self.wire = deque()
        self.prefill = self.manager("prefill", 1)
        self.home = self.manager("decode", 2)
        self.target = self.manager("decode", 3)
        self.decodes = {"tcp://decode:2": self.home, "tcp://decode:3": self.target}

    def manager(self, ip, port):
        mgr = MooncakeKVManager.__new__(MooncakeKVManager)
        mgr.customized_info_enabled = False
        mgr.exchange_aux_item_lens = False
        mgr.local_ip, mgr.rank_port = ip, port
        mgr.kv_args = SimpleNamespace(aux_data_ptrs=[], aux_item_lens=[])
        mgr.request_status = {}
        mgr.failure_lock = threading.Lock()
        mgr.failure_records = {}
        mgr.waiting_timeout = 5
        mgr.bootstrap_timeout = 3
        mgr.req_to_decode_prefix_len = {}
        mgr.transfer_infos = {}
        mgr._deferred_ack_targets = {}
        mgr._deferred_ack_poisoned_rooms = set()
        mgr.required_prefill_response_num_table = {}
        mgr.prefill_response_tracker = defaultdict(set)
        mgr.addr_to_rooms_tracker = defaultdict(set)
        mgr.defer_decode_allocation = True
        mgr.deferred_bootstrap = DeferredBootstrap(8) if ip == "prefill" else None
        mgr.enable_trace = False
        mgr.enable_staging = False
        mgr.is_dummy_cp_rank = False
        mgr._staging_outstanding = {}
        mgr._staging_lock = threading.Lock()
        mgr._prefill_unique_rank = Mock(return_value=0)
        mgr.get_session_id = Mock(return_value=f"session-{port}")
        mgr._send_multipart_locked = lambda endpoint, msg, **kw: self.wire.append(
            (endpoint, msg)
        )
        mgr.wire_codec = WireCodec(
            transport=TransportId.MOONCAKE,
            versions=MooncakeKVManager.supported_versions,
            bodies=MooncakeKVManager.wire_bodies,
        )
        return mgr

    def flush(self):
        seen = []
        while self.wire:
            endpoint, msg = self.wire.popleft()
            seen.append((endpoint, msg))
            if endpoint == "tcp://prefill:1":
                self.assertTrue(self.prefill._handle_bootstrap_message(msg))
            else:
                mgr = self.decodes[endpoint]
                mgr.apply_kv_status(mgr.wire_codec.decode(msg).body)
        return seen

    def receiver(self, mgr, *, rebind=False, room=1, version=HV1_TV2):
        receiver = MooncakeKVReceiver(mgr, "prefill:8998", room)
        receiver.rebind = rebind
        receiver.bootstrap_infos = [{"rank_ip": "prefill", "rank_port": 1}]
        mgr.prefill_info_table = {
            receiver.bootstrap_addr: PrefillServerInfo(
                attn_tp_size=1,
                attn_cp_size=1,
                dp_size=1,
                pp_size=1,
                page_size=1,
                kv_cache_dtype=None,
                follow_bootstrap_room=True,
                decode_allocation_policy="prefill_complete",
                target_tp_rank=0,
                target_tp_ranks=[0],
                target_cp_ranks=[0],
                target_pp_ranks=[0],
                required_dst_info_num=1,
                required_prefill_response_num=1,
                header_ver=version.header_ver,
                transport_ver=version.transport_ver,
            )
        }
        sock = SimpleNamespace(
            send_multipart=lambda msg: self.wire.append(("tcp://prefill:1", msg))
        )
        receiver._connect_to_bootstrap_server = Mock(
            return_value=(sock, threading.Lock())
        )
        with patch.object(receiver, "_setup_bootstrap_infos"):
            receiver.init(0)
        return receiver

    def ready_at_home(self):
        sender = MooncakeKVSender(self.prefill, "prefill:8998", 1)
        home = self.receiver(self.home)
        self.flush()
        sender.mark_prefill_complete()
        self.flush()
        self.assertEqual(home.poll(), KVPoll.WaitingForInput)
        return sender, home

    def test_detach_drops_the_room_without_an_abort(self):
        sender, home = self.ready_at_home()
        home.detach()
        self.assertEqual(self.flush(), [])
        self.assertNotIn(1, self.home.request_status)
        self.assertNotIn(1, self.home.addr_to_rooms_tracker["prefill:8998"])
        self.assertNotEqual(sender.poll(), KVPoll.Failed)
        # clear() after a detach is a no-op: still no abort.
        home.clear()
        self.assertEqual(self.flush(), [])

    def test_target_takes_the_ready_room_over(self):
        sender, home = self.ready_at_home()
        home.detach()
        target = self.receiver(self.target, rebind=True)
        self.assertEqual(target.poll(), KVPoll.Bootstrapping)
        seen = self.flush()
        self.assertEqual(peek_msg_type(seen[0][1][0]), MsgType.BOOTSTRAP_REBIND)
        self.assertEqual(seen[1][0], "tcp://decode:3")
        self.assertEqual(target.poll(), KVPoll.WaitingForInput)
        self.assertNotEqual(sender.poll(), KVPoll.Failed)
        self.assertEqual(
            self.prefill.deferred_bootstrap.rooms[1].endpoints, [("decode", 3)]
        )

    def test_success_and_failure_go_to_the_target_only(self):
        for failed in (False, True):
            with self.subTest(failed=failed):
                room = 2 if failed else 1
                sender = MooncakeKVSender(self.prefill, "prefill:8998", room)
                home = self.receiver(self.home, room=room)
                self.flush()
                sender.mark_prefill_complete()
                self.flush()
                home.detach()
                target = self.receiver(self.target, rebind=True, room=room)
                self.flush()
                if failed:
                    self.prefill.update_status(room, KVPoll.Failed)
                else:
                    # Only the target published destinations; the transfer's
                    # outcome goes to the ranks that did.
                    self.prefill.transfer_infos[room] = {
                        "session-3": SimpleNamespace(
                            endpoint="decode", dst_port=3, is_dummy=False
                        )
                    }
                    self.prefill.conclude_transfer(
                        bootstrap_room=room, status=KVPoll.Success
                    )
                seen = self.flush()
                self.assertEqual([endpoint for endpoint, _ in seen], ["tcp://decode:3"])
                self.assertEqual(
                    target.poll(), KVPoll.Failed if failed else KVPoll.Success
                )
                self.assertNotIn(room, self.home.request_status)

    def test_a_late_status_for_the_old_rank_is_dropped(self):
        sender, home = self.ready_at_home()
        home.detach()
        self.home.apply_prefill_status(
            bootstrap_room=1, status=KVPoll.Failed, prefill_rank=0
        )
        self.assertNotIn(1, self.home.request_status)
        self.assertEqual(self.home.failure_records, {})

    def test_the_new_rank_is_answered_in_the_version_it_spoke(self):
        sender, home = self.ready_at_home()
        home.detach()
        self.receiver(self.target, rebind=True)
        _, rebind = self.wire.popleft()
        self.assertEqual(self.prefill.wire_codec.decode(rebind).version, HV1_TV2)
        self.assertTrue(self.prefill._handle_bootstrap_message(rebind))
        self.assertEqual(self.prefill.peer_wire_version("decode", 3), HV1_TV2)
        ((endpoint, msg),) = self.wire
        self.assertEqual(endpoint, "tcp://decode:3")
        inbound = self.target.wire_codec.decode(msg)
        self.assertEqual(inbound.version, HV1_TV2)
        self.assertEqual(
            (inbound.body.room, inbound.body.status), (1, KVPoll.WaitingForInput)
        )
        self.wire.clear()

    def test_only_a_version_with_the_message_can_move_a_room(self):
        for version, expected in (
            (HV1_TV2, True),
            (WireVersion(header_ver=1, transport_ver=1), False),
            (LEGACY_WIRE, False),
        ):
            with self.subTest(version=version):
                receiver = self.receiver(self.home, room=10, version=version)
                self.assertEqual(receiver.can_rebind(), expected)
                receiver.detach()
                self.wire.clear()

    def test_a_target_whose_version_cannot_rebind_fails_the_request(self):
        # E.g. the target cached tv1 for this prefill before it was upgraded.
        sender, home = self.ready_at_home()
        home.detach()
        target = self.receiver(
            self.target, rebind=True, version=WireVersion(header_ver=1, transport_ver=1)
        )
        self.assertEqual(self.wire, deque())
        self.assertEqual(target.poll(), KVPoll.Failed)
        self.assertIn("BOOTSTRAP_REBIND", self.target.failure_records[1])

    def test_rebind_of_a_room_prefill_already_failed_fails_the_target(self):
        sender, home = self.ready_at_home()
        home.detach()
        self.prefill.update_status(1, KVPoll.Failed)
        self.flush()
        target = self.receiver(self.target, rebind=True)
        self.flush()
        self.assertEqual(target.poll(), KVPoll.Failed)


def _controller(num_ranks):
    ctl = DataParallelController.__new__(DataParallelController)
    ctl.workers = [MagicMock(name=f"worker_{i}") for i in range(num_ranks)]
    ctl.max_dp_size = ctl.launch_dp_size = num_ranks
    ctl.dp_active = [True] * num_ranks
    ctl.status = [True] * num_ranks
    ctl._active_workers = list(range(num_ranks))
    ctl._active_count_cache = num_ranks
    ctl._draining_slots = set()
    ctl.load_balance_method = LoadBalanceMethod.ROUND_ROBIN
    ctl.round_robin_counter = 0
    ctl.health_round_robin_counter = 0
    ctl.dp_budget = DPBudget(num_dp_ranks=num_ranks)
    ctl.rank_binder = DecodeRankBinder(num_ranks)
    ctl.load_snapshot_reader = SimpleNamespace(read_all=lambda: ctl.loads)
    ctl.loads = []
    ctl._last_bind_refresh_time = 0.0
    ctl._last_bind_log_time = float("inf")
    return ctl


def _tokenized(rid, room=5, routed=None, tokens=3):
    return SimpleNamespace(
        rid=rid,
        bootstrap_room=room,
        routed_dp_rank=routed,
        disagg_prefill_dp_rank=None,
        input_ids=[1] * tokens,
        input_embeds=None,
        mm_inputs=None,
        session_id=None,
        session_params=None,
        time_stats=None,
    )


class TestController(CustomTestCase):
    def setUp(self):
        super().setUp()
        pickle_ipc = patch.object(io_struct, "_USE_PICKLE_IPC", True)
        pickle_ipc.start()
        self.addCleanup(pickle_ipc.stop)

    def sent(self, ctl, rank):
        return [c.args[0] for c in ctl.workers[rank].send_pyobj.call_args_list]

    def test_dispatch_parks_a_copy_of_pd_requests_only(self):
        ctl = _controller(2)
        ctl.round_robin_scheduler(_tokenized("a"))
        ctl.round_robin_scheduler(_tokenized("no-room", room=None))
        ctl.round_robin_scheduler(_tokenized("HEALTH_CHECK_1"))
        warmup = _tokenized("warmup")
        warmup.bootstrap_host = FAKE_BOOTSTRAP_HOST
        ctl.round_robin_scheduler(warmup)
        self.assertEqual(list(ctl.rank_binder.parked), ["a"])
        self.assertEqual(ctl.rank_binder.parked["a"].home, 0)

    def test_multimodal_and_session_requests_are_not_parked(self):
        ctl = _controller(2)
        mm = _tokenized("mm")
        mm.mm_inputs = {"mm_items": []}
        session = _tokenized("session")
        session.session_params = {"id": "s"}
        session_id = _tokenized("session-id")
        session_id.session_id = "s"
        for req in (mm, session, session_id):
            ctl.round_robin_scheduler(req)
        self.assertEqual(ctl.rank_binder.parked, {})

    def test_switch_off_parks_nothing(self):
        ctl = _controller(2)
        ctl.rank_binder = None
        ctl.round_robin_scheduler(_tokenized("a"))
        self.assertEqual(len(self.sent(ctl, 0)), 1)

    def test_a_launcher_without_question_sockets_parks_nothing(self):
        ctl = _controller(2)
        ctl.parks_for_late_rank_bind = False
        ctl.round_robin_scheduler(_tokenized("a"))
        self.assertEqual(ctl.rank_binder.parked, {})
        self.assertEqual(len(self.sent(ctl, 0)), 1)

    def test_release_drops_the_copy_and_sends_no_answer(self):
        ctl = _controller(2)
        ctl._send_to_rank(0, _tokenized("a"))
        ctl._send_to_rank(1, _tokenized("b", room=7))
        ctl.handle_rank_bind(
            DecodeRankBindReq(rid="a", home_rank=0, bootstrap_room=5, release=True)
        )
        # Another attempt's release leaves that copy alone.
        ctl.handle_rank_bind(
            DecodeRankBindReq(rid="b", home_rank=1, bootstrap_room=8, release=True)
        )
        self.assertEqual(list(ctl.rank_binder.parked), ["b"])
        self.assertEqual(len(self.sent(ctl, 0)), 1)
        self.assertEqual(len(self.sent(ctl, 1)), 1)
        # No bind counted in flight on either rank.
        self.assertEqual(ctl.rank_binder.sent, [0, 0])

    def test_home_is_told_to_keep_a_request_on_the_least_loaded_rank(self):
        ctl = _controller(3)
        ctl.loads = [_load(0, bound=1), _load(1, bound=5), _load(2, bound=5)]
        req = _tokenized("a")
        ctl._send_to_rank(0, req)
        ctl.handle_rank_bind(DecodeRankBindReq(rid="a", home_rank=0, bootstrap_room=5))
        self.assertEqual(
            self.sent(ctl, 0)[1:],
            [DecodeRankBindOutput(rid="a", target_rank=0, bootstrap_room=5)],
        )
        self.assertEqual(self.sent(ctl, 1), [])
        self.assertEqual(self.sent(ctl, 2), [])

    def test_move_sends_the_notice_then_the_request_to_the_target(self):
        ctl = _controller(3)
        ctl.loads = [_load(0, bound=9), _load(1, bound=5), _load(2, bound=2)]
        req = _tokenized("a")
        ctl._send_to_rank(0, req)
        ctl.handle_rank_bind(
            DecodeRankBindReq(rid="a", home_rank=0, bootstrap_room=5, prefill_dp_rank=3)
        )
        self.assertEqual(
            self.sent(ctl, 0)[1:],
            [DecodeRankBindOutput(rid="a", target_rank=2, bootstrap_room=5)],
        )
        self.assertEqual(
            self.sent(ctl, 2),
            [
                DecodeRankBindOutput(
                    rid="a", target_rank=2, bootstrap_room=5, moved_in=True
                ),
                req,
            ],
        )
        self.assertEqual(req.disagg_prefill_dp_rank, 3)
        self.assertEqual(ctl.rank_binder.parked, {})
        # The target counts as one heavier before its next load report.
        self.assertEqual(ctl.rank_binder.load(2), 3)

    def test_a_moved_pinned_request_no_longer_names_its_rank(self):
        # The frontend counted it as pushed to rank 0, which received it; the
        # target's load report must not count it as received from the frontend.
        ctl = _controller(2)
        ctl.loads = [_load(0, bound=16), _load(1, bound=2)]
        req = _tokenized("a", routed=0)
        ctl._send_to_rank(0, req)
        ctl.handle_rank_bind(DecodeRankBindReq(rid="a", home_rank=0, bootstrap_room=5))
        self.assertIs(self.sent(ctl, 1)[-1], req)
        self.assertIsNone(req.routed_dp_rank)

    def test_a_draining_rank_is_not_a_target(self):
        ctl = _controller(3)
        ctl._draining_slots = {2}
        ctl.loads = [_load(0, bound=9), _load(1, bound=5), _load(2, bound=0)]
        ctl._send_to_rank(0, _tokenized("a"))
        ctl.handle_rank_bind(DecodeRankBindReq(rid="a", home_rank=0, bootstrap_room=5))
        self.assertEqual(
            self.sent(ctl, 0)[-1],
            DecodeRankBindOutput(rid="a", target_rank=1, bootstrap_room=5),
        )
        self.assertEqual(self.sent(ctl, 2), [])

    def test_abort_drops_the_parked_copy_and_reaches_every_rank(self):
        ctl = _controller(2)
        ctl.loads = [_load(0, bound=9), _load(1, bound=0)]
        ctl._send_to_rank(0, _tokenized("a"))
        abort = AbortReq(rid="a")
        ctl.dispatch_abort(abort)
        self.assertEqual(ctl.rank_binder.parked, {})
        self.assertEqual(self.sent(ctl, 1), [abort])
        # A question that crossed the abort keeps the request where it died.
        ctl.handle_rank_bind(DecodeRankBindReq(rid="a", home_rank=0, bootstrap_room=5))
        self.assertEqual(
            self.sent(ctl, 0)[-1],
            DecodeRankBindOutput(rid="a", target_rank=0, bootstrap_room=5),
        )
        self.assertEqual(self.sent(ctl, 1), [abort])


def _ray_stubs():
    """Enough of ray to import the Ray launcher on a machine without it."""
    import importlib.util
    import types

    if importlib.util.find_spec("ray") is not None:
        return {}
    fake_ray = types.ModuleType("ray")
    fake_ray.remote = lambda obj: obj
    fake_pg = types.ModuleType("ray.util.placement_group")
    fake_pg.PlacementGroup = object
    fake_sched = types.ModuleType("ray.util.scheduling_strategies")
    fake_sched.PlacementGroupSchedulingStrategy = object
    return {
        "ray": fake_ray,
        "ray.util": types.ModuleType("ray.util"),
        "ray.util.placement_group": fake_pg,
        "ray.util.scheduling_strategies": fake_sched,
    }


class TestRayLauncher(CustomTestCase):
    """Ray actors get no question socket: they never ask, and the controller
    parks nothing for them."""

    def setUp(self):
        super().setUp()
        import sys

        stubs = _ray_stubs()
        modules = patch.dict(sys.modules, stubs)
        modules.start()

        def restore():
            for name in list(sys.modules):
                if stubs and (
                    name == "sglang.srt.ray" or name.startswith("sglang.srt.ray.")
                ):
                    sys.modules.pop(name, None)
            modules.stop()

        self.addCleanup(restore)
        from sglang.srt.ray.data_parallel_controller import RayDataParallelController

        self.cls = RayDataParallelController

    def test_plain_dp_ranks_get_no_question_socket_and_nothing_is_parked(self):
        ctl = self.cls.__new__(self.cls)
        ctl.workers = [None, None]
        ctl.context = None
        ctl._launch_ray_tp_group = Mock()
        module = "sglang.srt.ray.data_parallel_controller"
        port_args = SimpleNamespace(
            tokenizer_ipc_name="t", detokenizer_ipc_name="d", instance_id="i"
        )
        fresh = lambda server_args: SimpleNamespace(
            dp_rank_bind_ipc_name="ipc:///tmp/nobody-binds-this",
            nccl_port=1,
            scheduler_input_ipc_name="s",
        )
        with (
            patch(
                f"{module}.get_parallel",
                return_value=SimpleNamespace(num_dp_ranks=2, node_rank=0),
            ),
            patch(f"{module}.PortArgs.init_new", side_effect=fresh),
            patch(f"{module}.bind_port"),
            patch(f"{module}.get_zmq_socket"),
        ):
            ctl.launch_dp_schedulers(SimpleNamespace(), port_args)
        launched = [c.args[1] for c in ctl._launch_ray_tp_group.call_args_list]
        self.assertEqual(len(launched), 2)
        self.assertEqual({a.dp_rank_bind_ipc_name for a in launched}, {""})
        self.assertFalse(self.cls.parks_for_late_rank_bind)
        self.assertTrue(DataParallelController.parks_for_late_rank_bind)


class TestQuerySocket(CustomTestCase):
    """The controller's socket sits on a port the OS picks; the port reaches the
    other nodes in the worker-port handshake."""

    def test_handshake_carries_the_port_to_the_other_nodes(self):
        ctl = DataParallelController.__new__(DataParallelController)
        handshake = WorkerPortHandshake(
            worker_ports=[1, 2], attn_tp_size=1, attn_cp_size=1, rank_bind_port=4321
        )
        ctl._receive_ports_as_client = Mock(return_value=handshake)
        parallel = SimpleNamespace(
            dist_init_addr="10.0.0.1:5000", node_rank=1, nnodes=2
        )
        with (
            patch(
                "sglang.srt.managers.data_parallel_controller.get_parallel",
                return_value=parallel,
            ),
            patch(
                "sglang.srt.managers.data_parallel_controller.get_exec",
                return_value=SimpleNamespace(
                    moe=SimpleNamespace(is_ep_offset_joiner=False)
                ),
            ),
        ):
            ports = ctl._broadcast_worker_ports(SimpleNamespace(), None)
        self.assertEqual(ports, [1, 2])
        self.assertEqual(ctl._rank_bind_port, 4321)

    def test_handshake_defaults_to_no_port(self):
        self.assertEqual(
            WorkerPortHandshake(
                worker_ports=[], attn_tp_size=1, attn_cp_size=1
            ).rank_bind_port,
            0,
        )
        self.assertEqual(DataParallelController._rank_bind_port, 0)

    def test_question_and_answer_cross_real_sockets(self):
        import zmq

        from sglang.srt.utils.network import (
            NetworkAddress,
            get_zmq_socket,
            get_zmq_socket_on_host,
        )

        for pickle_ipc in (True, False):
            with (
                self.subTest(pickle_ipc=pickle_ipc),
                patch.object(io_struct, "_USE_PICKLE_IPC", pickle_ipc),
            ):
                context = zmq.Context(1)
                port, pull = get_zmq_socket_on_host(
                    context, zmq.PULL, host="127.0.0.1", restrict_peers=True
                )
                push = get_zmq_socket(
                    context, zmq.PUSH, NetworkAddress("127.0.0.1", port).to_tcp(), False
                )
                try:
                    question = DecodeRankBindReq(
                        rid="a", home_rank=3, prefill_dp_rank=1
                    )
                    io_struct.sock_send(push, question)
                    self.assertTrue(pull.poll(5000))
                    self.assertEqual(io_struct.sock_recv(pull), question)
                finally:
                    push.close(0)
                    pull.close(0)
                    context.term()


class TestWire(CustomTestCase):
    def test_messages_survive_the_msgpack_codec(self):
        for msg in (
            DecodeRankBindReq(rid="a", home_rank=3, prefill_dp_rank=2),
            DecodeRankBindReq(rid="a", home_rank=3, bootstrap_room=4, release=True),
            DecodeRankBindOutput(rid="a", target_rank=5, moved_in=True),
        ):
            self.assertEqual(
                io_struct.msgpack_decode(io_struct.msgpack_encode(msg)), msg
            )

    def test_zero_counters_add_nothing_to_the_load_report(self):
        base = msgspec.msgpack.encode(LoadSnapshot(dp_rank=1))
        self.assertEqual(
            msgspec.msgpack.encode(
                LoadSnapshot(dp_rank=1, num_decode_bound_reqs=0, num_late_bound_reqs=0)
            ),
            base,
        )
        self.assertNotIn("num_decode_bound_reqs", LoadSnapshot().to_dict())

    def test_answer_travels_with_the_requests_of_its_dp_group(self):
        receiver = SchedulerRequestReceiver.__new__(SchedulerRequestReceiver)
        answer = DecodeRankBindOutput(rid="a", target_rank=1)
        work, control = receiver._split_work_and_control_reqs([answer, 7])
        self.assertEqual(work, [answer])
        self.assertEqual(control, [7])


class TestEventLoop(CustomTestCase):
    def setUp(self):
        super().setUp()
        pickle_ipc = patch.object(io_struct, "_USE_PICKLE_IPC", True)
        pickle_ipc.start()
        self.addCleanup(pickle_ipc.stop)
        import zmq

        self.zmq = zmq
        self.context = zmq.Context()
        self.sockets = []
        self.addCleanup(self.close)

    def close(self):
        for sock in self.sockets:
            sock.close(0)
        self.context.term()

    def pipe(self):
        name = f"inproc://pipe-{len(self.sockets)}"
        pull = self.context.socket(self.zmq.PULL)
        pull.bind(name)
        push = self.context.socket(self.zmq.PUSH)
        push.connect(name)
        self.sockets += [pull, push]
        return push, pull

    def controller(self):
        ctl = _controller(2)
        ctl.soft_watchdog = Mock()
        tokenizer, ctl.recv_from_tokenizer = self.pipe()
        ranks, ctl.recv_rank_bind = self.pipe()
        return ctl, tokenizer, ranks

    def test_questions_are_answered_during_a_tokenizer_backlog(self):
        ctl, tokenizer, ranks = self.controller()
        order = []
        ctl._dispatch_from_tokenizer = lambda req: order.append("tokenizer")
        ctl.handle_rank_bind = lambda query: order.append("bind")
        for i in range(200):
            io_struct.sock_send(tokenizer, AbortReq(rid=str(i)))
        for i in range(3):
            io_struct.sock_send(ranks, DecodeRankBindReq(rid=str(i), home_rank=0))
        ctl._serve_ready_sockets()
        self.assertEqual(order.count("tokenizer"), 200)
        self.assertEqual(order.count("bind"), 3)
        # One bounded turn of the tokenizer, then the questions.
        self.assertEqual(order.index("bind"), 64)
        self.assertGreaterEqual(ctl.soft_watchdog.feed.call_count, 203)

    def serve_backlog(self, ctl):
        """Serve a tokenizer that keeps 64 more requests queued for 4 turns."""
        sock = ctl.recv_from_tokenizer
        turns = []

        def recv(_sock, flags=0):
            if not turns or turns[-1] == 64:
                if len(turns) == 4:
                    raise self.zmq.ZMQError()
                turns.append(0)
            turns[-1] += 1
            return AbortReq(rid="x")

        with patch(
            "sglang.srt.managers.data_parallel_controller.sock_recv",
            side_effect=lambda s, flags=0: (
                recv(s, flags)
                if s is sock
                else (_ for _ in ()).throw(self.zmq.ZMQError())
            ),
        ):
            ctl._serve_ready_sockets()

    def test_expiry_and_load_reports_get_a_turn_during_a_backlog(self):
        ctl, _, _ = self.controller()
        order = []
        ctl._dispatch_from_tokenizer = lambda req: order.append("msg")
        ctl.rank_binder = Mock(expire=lambda: order.append("expire"))
        reader = Mock(spec=ZmqShmLoadSnapshotReader)
        reader.poll.side_effect = lambda: order.append("poll")
        ctl.load_snapshot_reader = reader
        self.serve_backlog(ctl)
        self.assertEqual(order.count("msg"), 4 * 64)
        # Before every turn of 64, and once more for the turn that finds none.
        for turn in range(5):
            start = turn * 66
            self.assertEqual(order[start : start + 2], ["expire", "poll"])
        self.assertEqual(order.count("expire"), 5)

    def test_switch_off_backlog_turns_only_drain(self):
        ctl, _, _ = self.controller()
        ctl.rank_binder = None
        ctl._dispatch_from_tokenizer = Mock()
        reader = Mock(spec=ZmqShmLoadSnapshotReader)
        ctl.load_snapshot_reader = reader
        with patch.object(
            ctl, "_drains_load_reports", wraps=ctl._drains_load_reports
        ) as drains:
            self.serve_backlog(ctl)
        self.assertEqual(ctl._dispatch_from_tokenizer.call_count, 4 * 64)
        # Checked once for the wake-up, not once per turn of 64.
        drains.assert_called_once_with()
        reader.poll.assert_not_called()

    def test_owned_load_reports_are_drained_as_they_arrive(self):
        ctl, _, _ = self.controller()
        read_fd, write_fd = os.pipe()
        self.addCleanup(os.close, read_fd)
        self.addCleanup(os.close, write_fd)
        reader = Mock(spec=ZmqShmLoadSnapshotReader)
        reader.fileno.return_value = read_fd
        ctl.load_snapshot_reader = reader
        poller = ctl._make_poller()
        self.assertIn(read_fd, [sock for sock, _ in poller.sockets])
        ctl._serve_ready_sockets()
        reader.poll.assert_called_once_with()
        # Switch off: the reader is left as it was.
        ctl.rank_binder = None
        reader.reset_mock()
        poller = ctl._make_poller()
        self.assertNotIn(read_fd, [sock for sock, _ in poller.sockets])
        ctl._serve_ready_sockets()
        reader.poll.assert_not_called()


class TestDecodeRank(CustomTestCase):
    """The decode rank's side, on a real prealloc queue list."""

    def queue_with(self, *entries, rank=0):
        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        queue.late_rank_bind = True
        queue._rank_bind_pending = {}
        queue._moved_in_rids = set()
        queue.num_late_bound_reqs = 0
        queue.queue = decode_queue(ListKind.PD_PREALLOC, entries)
        queue.pp_size, queue.tp_rank = 1, 0
        queue.gloo_group = object()
        self.questions = []
        queue.request_retirer = release_only_retirer()
        queue.scheduler = SimpleNamespace(
            dp_rank_for_bind=rank,
            _rank_bind_socket=object(),
            send_rank_bind_query=self.questions.append,
            metrics_reporter=SimpleNamespace(enable_metrics=False),
        )
        return queue

    def entry(self, rid="a", poll=KVPoll.WaitingForInput, **kwargs):
        req = FakeReq(
            rid=rid,
            bootstrap_room=1,
            bootstrap_host="prefill",
            bootstrap_port=8998,
            disagg_prefill_dp_rank=2,
            finished_reason=None,
            return_logprob=False,
            time_stats=MagicMock(),
            kv=SimpleNamespace(
                holds_kv=False, holds_mamba=False, retraction_backup=None
            ),
            cache_request_handle=None,
            kv_cache_backup=None,
        )
        receiver = Mock(poll=Mock(return_value=poll), conclude_state=None)
        return DecodeRequest(req=req, kv_receiver=receiver, **kwargs)

    def poll(self, queue):
        with (
            patch(
                "sglang.srt.disaggregation.decode.poll_and_all_reduce",
                side_effect=lambda receivers, group: [r.poll() for r in receivers],
            ),
            patch(
                "sglang.srt.disaggregation.decode._is_fake_transfer",
                return_value=False,
            ),
        ):
            queue._update_handshake_waiters()

    def test_a_prefill_that_cannot_move_the_room_releases_the_copy_once(self):
        entry = self.entry()
        entry.kv_receiver.can_rebind.return_value = False
        queue = self.queue_with(entry, rank=4)
        self.poll(queue)
        self.poll(queue)
        self.assertEqual(
            self.questions,
            [DecodeRankBindReq(rid="a", home_rank=4, bootstrap_room=1, release=True)],
        )
        self.assertTrue(entry.waiting_for_input)
        self.assertFalse(entry.rank_bind_pending)
        self.assertEqual(queue._rank_bind_pending, {})

    def test_a_late_bound_request_neither_asks_nor_releases(self):
        entry = self.entry(late_bound=True)
        entry.kv_receiver.can_rebind.return_value = False
        queue = self.queue_with(entry)
        self.poll(queue)
        self.assertEqual(self.questions, [])
        self.assertTrue(entry.waiting_for_input)

    def test_ready_prefill_asks_once_and_allocates_nothing_yet(self):
        entry = self.entry()
        queue = self.queue_with(entry, rank=4)
        self.poll(queue)
        self.poll(queue)
        self.assertEqual(
            self.questions,
            [
                DecodeRankBindReq(
                    rid="a", home_rank=4, bootstrap_room=1, prefill_dp_rank=2
                )
            ],
        )
        self.assertFalse(entry.waiting_for_input)
        self.assertTrue(entry.rank_bind_pending)
        self.assertEqual(queue.num_bound_waiting, 0)

    def test_unready_prefill_does_not_ask(self):
        entry = self.entry(poll=KVPoll.Bootstrapping)
        queue = self.queue_with(entry)
        self.poll(queue)
        self.assertEqual(self.questions, [])

    def test_answer_home_makes_the_request_allocatable(self):
        entry = self.entry()
        queue = self.queue_with(entry, rank=4)
        self.poll(queue)
        queue.on_rank_bind(
            DecodeRankBindOutput(rid="a", bootstrap_room=1, target_rank=4)
        )
        self.assertTrue(entry.waiting_for_input)
        self.assertTrue(entry.late_bound)
        self.assertFalse(entry.rank_bind_pending)
        self.assertEqual(queue.num_late_bound_reqs, 1)
        self.assertEqual(queue.num_bound_waiting, 1)
        self.poll(queue)
        self.assertEqual(len(self.questions), 1)
        entry.kv_receiver.detach.assert_not_called()

    def test_answer_elsewhere_drops_the_request_silently(self):
        entry, other = self.entry(), self.entry(rid="b", poll=KVPoll.Bootstrapping)
        queue = self.queue_with(entry, other, rank=4)
        receiver = entry.kv_receiver
        self.poll(queue)
        queue.on_rank_bind(
            DecodeRankBindOutput(rid="a", bootstrap_room=1, target_rank=7)
        )
        receiver.detach.assert_called_once_with()
        receiver.abort.assert_not_called()
        receiver.clear.assert_not_called()
        self.assertIsNone(entry.kv_receiver)
        self.assertEqual(list(queue.queue.items()), [other])
        self.assertIsNone(entry.req.owner_list)
        self.assertEqual(queue.num_late_bound_reqs, 0)
        self.assertFalse(entry.waiting_for_input)

    def test_answer_for_a_request_aborted_meanwhile_is_ignored(self):
        entry = self.entry()
        queue = self.queue_with(entry, rank=4)
        self.poll(queue)
        queue.queue._leave([entry.req])
        queue.on_rank_bind(
            DecodeRankBindOutput(rid="a", bootstrap_room=1, target_rank=7)
        )
        entry.kv_receiver.detach.assert_not_called()
        queue.on_rank_bind(DecodeRankBindOutput(rid="zz", target_rank=4))
        # A bind to this rank is confirmed even when the request is gone.
        self.assertEqual(queue.num_late_bound_reqs, 1)

    def test_moved_in_request_rebinds_and_never_asks(self):
        queue = self.queue_with(rank=7)
        queue._check_if_req_exceed_kv_capacity = Mock(return_value=False)
        entry = self.entry()
        queue._create_receiver_and_enqueue = Mock(return_value=entry)
        queue._init_receiver = Mock()
        queue.kv_manager = SimpleNamespace(
            prefill_info_table={"prefill:8998": SimpleNamespace(dp_size=4)},
            can_rebind_with=lambda info: True,
        )
        queue.on_rank_bind(
            DecodeRankBindOutput(
                rid="a", bootstrap_room=1, target_rank=7, moved_in=True
            )
        )
        with (
            patch(
                "sglang.srt.disaggregation.decode.is_unadmitted_reject",
                return_value=False,
            ),
            patch(
                "sglang.srt.disaggregation.decode._is_fake_transfer",
                return_value=False,
            ),
        ):
            queue.add(entry.req)
        self.assertTrue(entry.kv_receiver.rebind)
        self.assertTrue(entry.late_bound)
        queue._init_receiver.assert_called_once_with(entry, 2)
        self.assertEqual(queue.num_late_bound_reqs, 1)
        self.assertEqual(queue._moved_in_rids, set())
        # Bound to this rank before its (second) readiness arrives.
        queue.queue = decode_queue(ListKind.PD_PREALLOC, [entry])
        self.assertEqual(queue.num_bound_waiting, 1)
        self.poll(queue)
        self.assertEqual(self.questions, [])
        self.assertTrue(entry.waiting_for_input)

    def add_moved_in(self, queue, entry):
        queue.on_rank_bind(
            DecodeRankBindOutput(
                rid="a", bootstrap_room=1, target_rank=7, moved_in=True
            )
        )
        with (
            patch(
                "sglang.srt.disaggregation.decode.is_unadmitted_reject",
                return_value=False,
            ),
            patch(
                "sglang.srt.disaggregation.decode._is_fake_transfer",
                return_value=False,
            ),
        ):
            queue.add(entry.req)

    def test_moved_in_request_renegotiates_a_version_that_cannot_rebind(self):
        # The target cached tv1 for this prefill before it was upgraded; home
        # negotiated tv2 afterwards and moved the request here.
        queue = self.queue_with(rank=7)
        queue._check_if_req_exceed_kv_capacity = Mock(return_value=False)
        entry = self.entry()
        table = {
            "prefill:8998": SimpleNamespace(dp_size=4, transport_ver=1),
            "other:8998": SimpleNamespace(dp_size=4, transport_ver=1),
        }
        read_at_construction = []

        def create_receiver(req, **kwargs):
            read_at_construction.append(dict(table))
            move([entry], queue.queue)
            return entry

        queue._create_receiver_and_enqueue = create_receiver
        queue._init_receiver = Mock()
        fresh = SimpleNamespace(dp_size=4, transport_ver=2)
        pool = {
            "prefill:8998_0_0_0": [{"rank_ip": "10.0.0.1", "rank_port": 17000}],
            "other:8998_0_0_0": [{"rank_ip": "10.0.0.2", "rank_port": 17000}],
        }
        kv_manager = SimpleNamespace(
            prefill_info_table=table,
            connection_pool=pool,
            connection_lock=threading.Lock(),
            can_rebind_with=lambda info: info.transport_ver == 2,
            try_ensure_parallel_info=lambda addr: (
                table.setdefault(addr, fresh) is not None
            ),
        )
        kv_manager.forget_prefill = lambda addr: CommonKVManager.forget_prefill(
            kv_manager, addr
        )
        queue.kv_manager = kv_manager
        self.add_moved_in(queue, entry)
        # Dropped before the receiver exists, with the rank endpoints cached
        # for that prefill; other prefills keep theirs.
        self.assertNotIn("prefill:8998", read_at_construction[0])
        self.assertIn("other:8998", table)
        self.assertEqual(list(pool), ["other:8998_0_0_0"])
        self.assertTrue(entry.kv_receiver.rebind)
        self.assertTrue(entry.awaiting_prefill_dp_rank)
        queue._init_receiver.assert_not_called()
        # The slow path asks /route again and inits with the new version.
        queue._ensure_last_attempt_time = {}
        queue._ensure_retry_count = {}
        queue._ensure_retry_interval = 0
        queue._prefill_dp_rank_queries = {}
        queue._resolve_pending_reqs()
        self.assertIs(table["prefill:8998"], fresh)
        queue._init_receiver.assert_called_once_with(entry, 2)

    def test_rebind_after_forget_prefill_fetches_the_new_endpoint(self):
        # The prefill restarted on a new rank port. Before forget_prefill the
        # receiver reuses the cached endpoint; after it, init() asks the
        # bootstrap server again, registers, and sends to the new port.
        old = [{"rank_ip": "10.0.0.1", "rank_port": 17000}]
        kv_mgr = SimpleNamespace(
            prefill_info_table={"prefill:8998": SimpleNamespace()},
            connection_pool={"prefill:8998_0_0_0": old},
            connection_lock=threading.Lock(),
            is_mla_backend=False,
        )

        def setup():
            receiver = SimpleNamespace(
                kv_mgr=kv_mgr,
                bootstrap_addr="prefill:8998",
                bootstrap_room=1,
                prefill_dp_rank=0,
                target_tp_rank=0,
                target_tp_ranks=[0],
                target_cp_ranks=[0],
                target_pp_ranks=[0],
                _connection_pool_entries={},
                _get_bootstrap_info_from_server=Mock(
                    side_effect=lambda *a: {"rank_ip": "10.0.0.1", "rank_port": 18000}
                ),
                _register_kv_args=Mock(return_value=True),
            )
            CommonKVReceiver._setup_bootstrap_infos(receiver)
            return receiver

        stale = setup()
        self.assertEqual(stale.bootstrap_infos[0]["rank_port"], 17000)
        stale._get_bootstrap_info_from_server.assert_not_called()

        CommonKVManager.forget_prefill(kv_mgr, "prefill:8998")
        self.assertEqual(kv_mgr.prefill_info_table, {})
        self.assertEqual(kv_mgr.connection_pool, {})
        fresh = setup()
        self.assertEqual(fresh.bootstrap_infos[0]["rank_port"], 18000)
        fresh._register_kv_args.assert_called_once()
        self.assertEqual(
            kv_mgr.connection_pool["prefill:8998_0_0_0"][0]["rank_port"], 18000
        )

    def test_request_that_arrives_normally_is_not_marked(self):
        queue = self.queue_with(rank=7)
        queue._check_if_req_exceed_kv_capacity = Mock(return_value=False)
        entry = self.entry()
        entry.kv_receiver.rebind = False
        queue._create_receiver_and_enqueue = Mock(return_value=entry)
        queue._init_receiver = Mock()
        queue.kv_manager = SimpleNamespace(
            prefill_info_table={"prefill:8998": SimpleNamespace(dp_size=4)},
            can_rebind_with=lambda info: True,
        )
        with (
            patch(
                "sglang.srt.disaggregation.decode.is_unadmitted_reject",
                return_value=False,
            ),
            patch(
                "sglang.srt.disaggregation.decode._is_fake_transfer",
                return_value=False,
            ),
        ):
            queue.add(entry.req)
        self.assertFalse(entry.kv_receiver.rebind)
        self.assertFalse(entry.late_bound)

    def test_multimodal_and_session_requests_stay_home_without_asking(self):
        for name in ("multimodal_inputs", "session_id", "session"):
            with self.subTest(name=name):
                entry = self.entry()
                setattr(entry.req, name, object())
                queue = self.queue_with(entry)
                self.poll(queue)
                self.assertEqual(self.questions, [])
                self.assertTrue(entry.waiting_for_input)

    def test_a_rank_without_the_controller_socket_does_not_ask(self):
        entry = self.entry()
        queue = self.queue_with(entry)
        queue.scheduler._rank_bind_socket = None
        self.poll(queue)
        self.assertEqual(self.questions, [])
        self.assertTrue(entry.waiting_for_input)

    def poll_with_abort(self, queue):
        with patch("sglang.srt.disaggregation.decode.prepare_abort") as abort:
            self.poll(queue)
        return abort

    def test_failure_while_asking_aborts_only_after_an_answer_to_stay(self):
        entry = self.entry()
        queue = self.queue_with(entry, rank=4)
        self.poll(queue)
        entry.kv_receiver.poll.return_value = KVPoll.Failed
        self.poll_with_abort(queue).assert_not_called()
        queue.on_rank_bind(
            DecodeRankBindOutput(rid="a", bootstrap_room=1, target_rank=4)
        )
        self.assertFalse(entry.waiting_for_input)
        self.poll_with_abort(queue).assert_called_once()

    def test_failure_while_asking_then_a_move_leaves_silently(self):
        entry = self.entry()
        queue = self.queue_with(entry, rank=4)
        receiver = entry.kv_receiver
        self.poll(queue)
        receiver.poll.return_value = KVPoll.Failed
        self.poll_with_abort(queue).assert_not_called()
        queue.on_rank_bind(
            DecodeRankBindOutput(rid="a", bootstrap_room=1, target_rank=7)
        )
        # The target rebinds the room and reports the failure; nothing here.
        receiver.detach.assert_called_once_with()
        self.assertEqual(list(queue.queue.items()), [])
        self.poll_with_abort(queue).assert_not_called()

    def test_an_answer_for_another_attempt_is_ignored(self):
        entry = self.entry()
        queue = self.queue_with(entry, rank=4)
        self.poll(queue)
        queue.on_rank_bind(
            DecodeRankBindOutput(rid="a", bootstrap_room=99, target_rank=7)
        )
        entry.kv_receiver.detach.assert_not_called()
        self.assertTrue(entry.rank_bind_pending)
        self.assertIn(entry.req.owner_list, (queue.queue,))

    def test_switch_off_keeps_the_old_path(self):
        entry = self.entry()
        queue = self.queue_with(entry)
        queue.late_rank_bind = False
        self.poll(queue)
        self.assertEqual(self.questions, [])
        self.assertTrue(entry.waiting_for_input)


MOVE_SESSION_ID = "SGLANG_DISAGG_DECODE_LATE_RANK_BIND_MOVE_SESSION_ID"


class TestMoveSessionId(CustomTestCase):
    """SGLANG_DISAGG_DECODE_LATE_RANK_BIND_MOVE_SESSION_ID: a top-level
    session_id (a routing identity, e.g. Dynamo's agent session) no longer
    pins a request to its arrival rank when the server keeps no session KV."""

    def setUp(self):
        super().setUp()
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")
        pickle_ipc = patch.object(io_struct, "_USE_PICKLE_IPC", True)
        pickle_ipc.start()
        self.addCleanup(pickle_ipc.stop)

    def switch(self, value):
        return patch.dict("os.environ", {MOVE_SESSION_ID: value})

    def radix_sessions(self):
        override = get_context().override_server_args(enable_session_radix_cache=True)
        override.install()
        self.addCleanup(override.restore)

    def test_off_by_default_session_id_keeps_home(self):
        req = SimpleNamespace(session_id="s")
        with patch.dict("os.environ", {}, clear=False):
            os.environ.pop(MOVE_SESSION_ID, None)
            self.assertEqual(home_rank_reason(req), "session_id")
            self.assertTrue(keeps_home_rank(req))
        with self.switch("0"):
            self.assertTrue(keeps_home_rank(req))

    def test_on_session_id_alone_may_move(self):
        with self.switch("1"):
            self.assertIsNone(home_rank_reason(SimpleNamespace(session_id="s")))
            self.assertFalse(keeps_home_rank(SimpleNamespace(session_id=None)))

    def test_on_other_session_state_and_multimodal_still_keep_home(self):
        with self.switch("1"):
            for name, reason in (
                ("session_params", "session"),
                ("session", "session"),
                ("mm_inputs", "multimodal"),
                ("multimodal_inputs", "multimodal"),
            ):
                with self.subTest(name=name):
                    req = SimpleNamespace(session_id="s")
                    setattr(req, name, object())
                    self.assertEqual(home_rank_reason(req), reason)

    def test_on_radix_sessions_keep_session_id_home(self):
        self.radix_sessions()
        with self.switch("1"):
            self.assertEqual(
                home_rank_reason(SimpleNamespace(session_id="s")), "session_id"
            )

    def test_controller_parks_session_id_only_with_the_switch(self):
        for value, parked in (("0", []), ("1", ["sid"])):
            with self.subTest(switch=value), self.switch(value):
                ctl = _controller(2)
                req = _tokenized("sid")
                req.session_id = "s"
                ctl.round_robin_scheduler(req)
                self.assertEqual(list(ctl.rank_binder.parked), parked)
                counters = ctl.rank_binder.counters()
                self.assertEqual(counters["parked"], len(parked))
                self.assertEqual(counters.get("skip_session_id", 0), 1 - len(parked))

    def test_decode_rank_asks_for_session_id_only_with_the_switch(self):
        helper = TestDecodeRank()
        for value, asks in (("0", 0), ("1", 1)):
            with self.subTest(switch=value), self.switch(value):
                entry = helper.entry()
                entry.req.session_id = "s"
                queue = helper.queue_with(entry, rank=4)
                helper.poll(queue)
                self.assertEqual(len(helper.questions), asks)
                self.assertEqual(entry.rank_bind_pending, bool(asks))
                self.assertEqual(entry.waiting_for_input, not asks)

    def test_moved_session_id_request_is_resent_to_the_target(self):
        with self.switch("1"):
            ctl = _controller(2)
            ctl.loads = [_load(0, bound=3), _load(1, bound=0)]
            req = _tokenized("sid")
            req.session_id = "s"
            ctl._send_to_rank(0, req)
            ctl.handle_rank_bind(
                DecodeRankBindReq(rid="sid", home_rank=0, bootstrap_room=5)
            )
            resent = [m for m in TestController.sent(None, ctl, 1) if m is req]
            self.assertEqual(len(resent), 1)
            self.assertEqual(resent[0].session_id, "s")
            self.assertEqual(ctl.rank_binder.counters()["moved"], 1)


class TestCounters(CustomTestCase):
    def test_stay_reasons_and_releases_are_counted(self):
        binder = _binder([0, 0, 5, 5], pin_cap=8)
        req = SimpleNamespace(rid="a", bootstrap_room=1, input_ids=[1])
        binder.park(req, 0)
        self.assertEqual(binder.decide("a", 0, range(4), room=1, now=0.0)[0], 0)
        binder.park(SimpleNamespace(rid="b", bootstrap_room=1, input_ids=[1]), 2)
        self.assertEqual(binder.decide("b", 2, range(4), room=1, now=0.0)[0], 1)
        pinned = SimpleNamespace(
            rid="c", bootstrap_room=1, input_ids=[1], routed_dp_rank=3
        )
        binder.park(pinned, 3)
        self.assertEqual(binder.decide("c", 3, range(4), room=1, now=0.0)[0], 3)
        binder.decide("gone", 1, range(4), room=1, now=0.0)
        binder.park(SimpleNamespace(rid="d", bootstrap_room=2, input_ids=[1]), 0)
        binder.release("d", room=2)
        binder.note_skipped("session_id")
        self.assertEqual(
            binder.counters(),
            {
                "parked": 4,
                "asked": 4,
                "released": 1,
                "moved": 1,
                "stay": 3,
                "unknown": 1,
                "stay_load": 1,
                "stay_pinned": 1,
                "stay_unknown": 1,
                "skip_session_id": 1,
            },
        )

    def test_the_controller_logs_counters_when_nobody_asks(self):
        ctl = _controller(2)
        ctl._last_bind_counters_log_time = 0.0
        ctl._last_bind_counters = None
        ctl.rank_binder.note_skipped("session_id")
        with patch("sglang.srt.managers.data_parallel_controller.logger.info") as info:
            ctl._maybe_log_rank_bind_counters()
            ctl._last_bind_counters_log_time = 0.0
            ctl._maybe_log_rank_bind_counters()  # unchanged: no second line
        info.assert_called_once()
        self.assertIn("skip_session_id=1", info.call_args.args[1])


if __name__ == "__main__":
    unittest.main()
