"""Request-group epoch fences must reject unknown, expired, stale, duplicate,
and malformed inputs while deterministically superseding older epochs and
evicting oldest same-epoch lanes beyond max_inflight."""

import unittest

import msgspec

from sglang.srt.managers.scheduler_components.request_groups import (
    MAX_EPOCH,
    MAX_GROUP_ID_LEN,
    MAX_MAX_INFLIGHT,
    GroupMember,
    RequestGroupParams,
    RequestGroupTable,
    parse_request_group,
    request_group_runtime_error,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _advance(
    table: RequestGroupTable,
    *,
    group_id: str,
    epoch: int = 0,
    max_inflight: int = 1,
    create: bool = False,
    close: bool = False,
    tick: float = 1.0,
    active: set[str] | None = None,
    live: tuple[GroupMember, ...] = (),
):
    return table.advance_epoch(
        group_id=group_id,
        epoch=epoch,
        max_inflight=max_inflight,
        create=create,
        close=close,
        now_tick=tick,
        timestamp_ns=int(tick * 10),
        active_group_ids=active if active is not None else set(),
        live_members=live,
    )


def _admit(
    table: RequestGroupTable,
    *,
    group_id: str,
    epoch: int,
    rid: str,
    tick: float = 1.0,
    active: set[str] | None = None,
    live: tuple[GroupMember, ...] = (),
):
    decision = table.plan_admission(
        group=RequestGroupParams(id=group_id, epoch=epoch),
        rid=rid,
        now_tick=tick,
        timestamp_ns=int(tick * 10),
        active_group_ids=active if active is not None else set(),
        live_members=live,
    )
    if decision.admitted:
        table.commit_admission(group_id, decision, tick)
    return decision


class TestRequestGroupValidation(CustomTestCase):
    def test_parse_rejects_malformed_and_boundary_violating_inputs(self):
        bad_inputs = [
            "not-a-dict",
            {"id": "g1"},
            {"id": "g1", "epoch": 0, "extra": 1},
            {"id": "", "epoch": 0},
            {"id": "   ", "epoch": 0},
            {"id": "x" * (MAX_GROUP_ID_LEN + 1), "epoch": 0},
            {"id": "g1", "epoch": -1},
            {"id": "g1", "epoch": True},
            {"id": "g1", "epoch": "1"},
            {"id": "g1", "epoch": MAX_EPOCH + 1},
        ]
        for raw in bad_inputs:
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    parse_request_group(raw)

    def test_params_msgpack_preserves_positional_array_wire_layout(self):
        params = parse_request_group({"id": "grp-42", "epoch": MAX_EPOCH})
        payload = msgspec.msgpack.encode(params)
        self.assertEqual(msgspec.msgpack.decode(payload), ["grp-42", MAX_EPOCH])

    def test_runtime_guard_rejects_unsupported_topologies_and_accepts_pinned_dp(self):
        base = dict(
            disagg_enabled=False,
            language_only=False,
            dllm_enabled=False,
            spec_enabled=False,
            elastic_ep_enabled=False,
            tokenizer_worker_num=1,
            num_dp_ranks=1,
            routed_dp_rank=None,
            is_single_token_read=False,
        )
        self.assertIsNone(request_group_runtime_error(**base))
        self.assertIsNone(
            request_group_runtime_error(
                **(base | {"num_dp_ranks": 4, "routed_dp_rank": 2})
            )
        )
        for overrides in (
            {"disagg_enabled": True},
            {"language_only": True},
            {"dllm_enabled": True},
            {"spec_enabled": True},
            {"elastic_ep_enabled": True},
            {"tokenizer_worker_num": 2},
            {"is_single_token_read": True},
            {"num_dp_ranks": 2, "routed_dp_rank": None},
            {"num_dp_ranks": 2, "routed_dp_rank": 2},
            {"num_dp_ranks": 2, "routed_dp_rank": True},
            {"num_dp_ranks": 1, "routed_dp_rank": 1},
        ):
            with self.subTest(overrides=overrides):
                self.assertIsNotNone(request_group_runtime_error(**(base | overrides)))


class TestRequestGroupTableProtocol(CustomTestCase):
    def test_uncommitted_admission_does_not_extend_idle_timeout(self):
        table = RequestGroupTable(idle_ttl_s=10.0)
        _advance(table, group_id="idle", epoch=1, create=True, tick=1.0)
        plan = table.plan_admission(
            group=RequestGroupParams(id="idle", epoch=2),
            rid="invalid",
            now_tick=10.0,
            timestamp_ns=100,
            active_group_ids=set(),
            live_members=(),
        )
        self.assertTrue(plan.admitted)
        late = _admit(table, group_id="idle", epoch=2, rid="late", tick=11.0)
        self.assertEqual(late.reject_status_code, 404)

    def test_monotonic_epoch_fence_idempotent_advance_and_preserved_cap(self):
        table = RequestGroupTable(max_groups=8, idle_ttl_s=60.0)
        created = _advance(
            table, group_id="g1", epoch=2, max_inflight=2, create=True, tick=10.0
        )
        self.assertTrue(created.created)
        self.assertIsNone(created.error)
        self.assertEqual(created.floor_epoch, 2)

        stale = _admit(table, group_id="g1", epoch=1, rid="r-stale", tick=11.0)
        self.assertFalse(stale.admitted)
        self.assertEqual(stale.reject_err_type, "stale_epoch")
        self.assertEqual(stale.reject_status_code, 409)
        self.assertEqual(stale.floor_epoch, 2)

        r0 = _admit(table, group_id="g1", epoch=2, rid="r0", tick=12.0)
        self.assertTrue(r0.admitted)
        self.assertEqual(r0.ordinal, 0)
        self.assertEqual(r0.victim_rids, ())

        # Unsorted snapshot must still cancel victims in deterministic ordinal order.
        live = (
            GroupMember(rid="r1", epoch=2, ordinal=1),
            GroupMember(rid="r0", epoch=2, ordinal=0),
        )
        dup = _admit(
            table, group_id="g1", epoch=2, rid="r0", tick=12.5, active={"g1"}, live=live
        )
        self.assertFalse(dup.admitted)
        self.assertEqual(dup.reject_err_type, "duplicate_rid")
        self.assertEqual(dup.reject_status_code, 409)

        # Higher epoch on admit atomically advances the floor and cancels all older lanes.
        higher = _admit(
            table, group_id="g1", epoch=4, rid="r2", tick=13.0, active={"g1"}, live=live
        )
        self.assertTrue(higher.admitted)
        self.assertEqual(higher.floor_epoch, 4)
        self.assertEqual(higher.victim_rids, ("r0", "r1"))

        # Advancing with default max_inflight=1 preserves the group's stored K=2 cap.
        bumped = _advance(
            table,
            group_id="g1",
            epoch=5,
            max_inflight=1,
            tick=13.5,
            active={"g1"},
            live=(GroupMember(rid="r2", epoch=4, ordinal=higher.ordinal),),
        )
        self.assertTrue(bumped.advanced)
        self.assertEqual(bumped.max_inflight, 2)
        self.assertEqual(bumped.victim_rids, ("r2",))

        # Equal and lower control advances are idempotent and cancel nothing.
        for req_epoch in (5, 4):
            with self.subTest(req_epoch=req_epoch):
                noop = _advance(
                    table,
                    group_id="g1",
                    epoch=req_epoch,
                    tick=14.0,
                    active={"g1"},
                    live=(GroupMember(rid="r3", epoch=5, ordinal=2),),
                )
                self.assertIsNone(noop.error)
                self.assertFalse(noop.advanced)
                self.assertEqual(noop.floor_epoch, 5)
                self.assertEqual(noop.max_inflight, 2)
                self.assertEqual(noop.victim_rids, ())

    def test_same_epoch_racing_evicts_oldest_lanes_beyond_max_inflight(self):
        table = RequestGroupTable(max_groups=8, idle_ttl_s=60.0)
        _advance(table, group_id="race", epoch=0, max_inflight=2, create=True, tick=1.0)
        d0 = _admit(table, group_id="race", epoch=0, rid="lane-0", tick=2.0)
        d1 = _admit(
            table,
            group_id="race",
            epoch=0,
            rid="lane-1",
            tick=3.0,
            active={"race"},
            live=(GroupMember(rid="lane-0", epoch=0, ordinal=d0.ordinal),),
        )
        self.assertEqual(d1.victim_rids, ())

        # Third concurrent lane at K=2 evicts the oldest ordinal even with reversed input.
        d2 = _admit(
            table,
            group_id="race",
            epoch=0,
            rid="lane-2",
            tick=4.0,
            active={"race"},
            live=(
                GroupMember(rid="lane-1", epoch=0, ordinal=d1.ordinal),
                GroupMember(rid="lane-0", epoch=0, ordinal=d0.ordinal),
            ),
        )
        self.assertTrue(d2.admitted)
        self.assertEqual(d2.victim_rids, ("lane-0",))

    def test_expired_and_closed_groups_fail_closed_without_resurrection(self):
        table = RequestGroupTable(max_groups=4, idle_ttl_s=10.0)
        _advance(table, group_id="g-ttl", epoch=5, create=True, tick=100.0)

        # Active member protects the group past idle_ttl_s.
        still_alive = _advance(
            table,
            group_id="g-ttl",
            epoch=6,
            tick=120.0,
            active={"g-ttl"},
            live=(GroupMember(rid="r-old", epoch=5, ordinal=0),),
        )
        self.assertIsNone(still_alive.error)
        self.assertTrue(still_alive.advanced)
        self.assertEqual(still_alive.victim_rids, ("r-old",))

        # Once idle for >= idle_ttl_s, the group expires and late epochs fail closed.
        expired_admit = _admit(
            table, group_id="g-ttl", epoch=0, rid="r-late", tick=130.0
        )
        self.assertFalse(expired_admit.admitted)
        self.assertEqual(expired_admit.reject_err_type, "unknown_request_group")
        self.assertEqual(expired_admit.reject_status_code, 404)

        # Explicit close cancels all live members and prevents subsequent reuse.
        _advance(
            table, group_id="g-close", epoch=1, max_inflight=2, create=True, tick=131.0
        )
        closed = _advance(
            table,
            group_id="g-close",
            epoch=1,
            close=True,
            tick=132.0,
            active={"g-close"},
            live=(
                GroupMember(rid="b", epoch=1, ordinal=2),
                GroupMember(rid="a", epoch=1, ordinal=1),
            ),
        )
        self.assertTrue(closed.closed)
        self.assertEqual(closed.victim_rids, ("a", "b"))
        after_close = _admit(table, group_id="g-close", epoch=2, rid="c", tick=133.0)
        self.assertFalse(after_close.admitted)
        self.assertEqual(after_close.reject_status_code, 404)

    def test_capacity_exhaustion_protects_active_groups_and_rejects_bad_controls(self):
        table = RequestGroupTable(max_groups=1, idle_ttl_s=10.0)
        first = _advance(table, group_id="g1", epoch=0, create=True, tick=1.0)
        self.assertIsNone(first.error)

        full = _advance(
            table, group_id="g2", epoch=0, create=True, tick=20.0, active={"g1"}
        )
        self.assertEqual(full.status_code, 503)

        bad_cap = _advance(
            table,
            group_id="g3",
            epoch=0,
            max_inflight=MAX_MAX_INFLIGHT + 1,
            create=True,
            tick=21.0,
        )
        self.assertEqual(bad_cap.status_code, 400)

        bad_create_close = _advance(
            table, group_id="g3", epoch=0, create=True, close=True, tick=22.0
        )
        self.assertEqual(bad_create_close.status_code, 400)


if __name__ == "__main__":
    unittest.main()
