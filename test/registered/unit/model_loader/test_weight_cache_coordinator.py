"""CPU tests for rank synchronization in snapshot loading (weight_cache/coordinator.py)."""

import datetime
import multiprocessing as mp
import tempfile
import threading
import types
import unittest
from unittest import mock

import msgspec
import torch.distributed as dist

from sglang.srt.weight_cache import coordinator
from sglang.srt.weight_cache.coordinator import (
    RankMessage,
    RankSyncError,
    decode_payloads,
    sync_ranks,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _Group:
    """The parts of a GroupCoordinator that sync_ranks uses."""

    def __init__(self, *, rank, others, cpu_group=object(), arrives=None, ranks=None):
        self.rank_in_group = rank
        self.world_size = len(others) + 1
        self.cpu_group = cpu_group
        if ranks is not None:
            self.ranks = ranks
        self._arrives = (
            [coordinator._pack(other) for other in others]
            if arrives is None
            else arrives
        )
        self.calls = []

    def barrier(self):
        self.calls.append("barrier")

    def all_gather_object(self, obj):
        self.calls.append("gather")
        gathered = list(self._arrives)
        gathered.insert(self.rank_in_group, obj)
        return gathered


def _pair(name, value):
    """One field of a msgpack map."""
    return msgspec.msgpack.encode(name) + msgspec.msgpack.encode(value)


def _sync_on_every_rank(messages):
    """What each rank gets, or the report it raises, when the ranks send ``messages``."""
    outcomes = []
    for rank, mine in enumerate(messages):
        others = messages[:rank] + messages[rank + 1 :]
        try:
            outcomes.append(
                sync_ranks(group=_Group(rank=rank, others=others), message=mine)
            )
        except RankSyncError as e:
            outcomes.append(str(e))
    return outcomes


class TestSyncRanks(CustomTestCase):
    def _one_report(self, messages):
        reports = _sync_on_every_rank(messages)
        self.assertIsInstance(reports[0], str)
        self.assertEqual(reports, [reports[0]] * len(messages))
        return reports[0]

    def test_one_rank_syncs_without_a_collective(self):
        msg = RankMessage(agree=b"a", payload=b"p")
        alone = _Group(rank=0, others=[])
        for group in (None, alone):
            self.assertEqual(sync_ranks(group=group, message=msg), [msg])
            for error in ("boom", ""):
                with self.assertRaisesRegex(RankSyncError, f"rank 0: {error}"):
                    sync_ranks(group=group, message=RankMessage(error=error))
        self.assertEqual(alone.calls, [])

    def test_every_rank_gets_messages_in_rank_order_and_decodes_payloads(self):
        class _Item(msgspec.Struct, frozen=True):
            rank: int

        for ranks in (2, 3):
            messages = [
                RankMessage(
                    agree=b"same",
                    payload=msgspec.msgpack.encode(_Item(rank=rank)),
                )
                for rank in range(ranks)
            ]
            gathered = _sync_on_every_rank(messages)
            self.assertEqual(gathered, [messages] * ranks)
            self.assertEqual(
                decode_payloads(gathered[0], _Item),
                [_Item(rank=r) for r in range(ranks)],
            )

    def test_barrier_comes_before_the_gather(self):
        group = _Group(rank=1, others=[RankMessage()])
        sync_ranks(group=group, message=RankMessage())
        self.assertEqual(group.calls, ["barrier", "gather"])

    def test_an_error_on_any_rank_fails_every_rank_with_one_report(self):
        report = self._one_report(
            [
                RankMessage(agree=b"x"),
                RankMessage(error="no snapshot"),
                RankMessage(agree=b"x"),
            ]
        )
        self.assertTrue(report.startswith("3 rank(s) synced and cannot go on"), report)
        self.assertIn("rank 1: no snapshot", report)
        self.assertNotIn("disagree", report)
        self.assertIn(
            "rank 0: leader",
            self._one_report([RankMessage(error="leader"), RankMessage()]),
        )
        report = self._one_report([RankMessage(error="e0"), RankMessage(error="e1")])
        self.assertIn("rank 0: e0; rank 1: e1", report)

    def test_different_agree_values_fail_every_rank_with_one_report(self):
        same_start = b"\x92\xd9\x40" + b"f" * 64
        report = self._one_report(
            [
                RankMessage(agree=same_start + b"hit"),
                RankMessage(agree=same_start + b"miss"),
            ]
        )
        self.assertIn("rank 0 hold 70 bytes with digest ", report)
        self.assertIn("rank 1 hold 71 bytes with digest ", report)
        report = self._one_report(
            [
                RankMessage(agree=b"\x01"),
                RankMessage(agree=b"\x02"),
                RankMessage(agree=b"\x01"),
            ]
        )
        first, second = report.split("ranks [0, 2] hold ")[1].split("; rank 1 hold ")
        self.assertNotEqual(first, second)

    def test_a_failed_rank_is_not_compared(self):
        report = self._one_report(
            [
                RankMessage(agree=b"x"),
                RankMessage(error="e1"),
                RankMessage(error="e2"),
            ]
        )
        self.assertIn("rank 1: e1; rank 2: e2", report)
        self.assertNotIn("disagree", report)

    def test_errors_and_disagreement_are_both_reported_on_every_rank(self):
        report = self._one_report(
            [
                RankMessage(agree=b"\x01"),
                RankMessage(agree=b""),
                RankMessage(error="e"),
            ]
        )
        self.assertIn("rank 2: e", report)
        self.assertIn("rank 1 hold 0 bytes", report)

    def test_an_unsendable_message_is_reported_as_that_ranks_error(self):
        class Renamed(
            RankMessage, frozen=True, kw_only=True, rename={"error": "reason"}
        ):
            pass

        class Text(str):
            def encode(self, *args):
                raise RuntimeError("no")

        class Unprintable(Exception):
            def __str__(self):
                raise RuntimeError("no")

        class Raises(bytes):
            def __len__(self):
                raise Unprintable()

        too_big = RankMessage(payload=bytes(coordinator._MAX_MESSAGE_BYTES))
        cases = {
            "RankMessage.agree and RankMessage.payload must be bytes": RankMessage(
                payload=object()
            ),
            "RankMessage.error is not a str": RankMessage(error=4),
            "TypeError: RankMessage.error is not a str": RankMessage(
                error=Text("veto")
            ),
            "must be bytes": RankMessage(agree=Raises(b"x")),
            "the limit is": too_big,
            "it is not a RankMessage": "not a message",
            "TypeError: it is not a RankMessage": Renamed(error="checkpoint corrupt"),
        }
        for expected, bad in cases.items():
            report = self._one_report([RankMessage(), bad])
            self.assertIn("rank 1: this rank's message cannot be sent", report)
            self.assertIn(expected, report)
            with self.assertRaisesRegex(
                RankSyncError, "rank 0: this rank's message cannot be sent"
            ):
                sync_ranks(group=None, message=bad)
        report = self._one_report([RankMessage(error="bad \ud800")])
        self.assertIn("rank 0: bad \\ud800", report)

    def test_an_unreadable_gathered_message_is_that_ranks_error(self):
        good = coordinator._pack(RankMessage())
        wire = msgspec.msgpack.decode(good)
        unreadable_messages = (
            b"\xc1",
            None,
            msgspec.msgpack.encode({}),
            msgspec.msgpack.encode(dict(wire, agree=3)),
            msgspec.msgpack.encode(dict(wire, unexpected="fail")),
            msgspec.msgpack.encode({k: v for k, v in wire.items() if k != "error"}),
            msgspec.msgpack.encode(dict(wire, payload=bytes(1 << 20))),
            bytearray(good),
            b"\x84" + _pair("error", "checkpoint corrupt") + good[1:],
            b"\x84" + good[1:] + _pair("agree", b"x"),
            b"\x84" + good[1:] + _pair("payload", b"x"),
            b"\xde\x00\x03" + good[1:],
        )
        for unreadable in unreadable_messages:
            group = _Group(rank=0, others=[None, None], arrives=[good, unreadable])
            with self.assertRaisesRegex(
                RankSyncError, "rank 2: its message cannot be read"
            ):
                sync_ranks(group=group, message=RankMessage())

    def test_a_failed_gather_is_not_masked(self):
        class Broken(_Group):
            def all_gather_object(self, obj):
                raise RuntimeError("connection closed by peer")

        with self.assertRaisesRegex(RuntimeError, "connection closed by peer"):
            sync_ranks(
                group=Broken(rank=0, others=[RankMessage()]), message=RankMessage()
            )

    def test_a_group_without_its_process_group_does_not_sync(self):
        destroyed = _Group(rank=0, others=[RankMessage()], cpu_group=None)
        with self.assertRaisesRegex(RankSyncError, "no CPU process group"):
            sync_ranks(group=destroyed, message=RankMessage())
        self.assertEqual(destroyed.calls, [])

    def test_a_group_whose_ranks_are_not_ascending_does_not_sync(self):
        permuted = _Group(rank=0, others=[RankMessage()], ranks=[1, 0])
        with self.assertRaisesRegex(RankSyncError, r"not in ascending order: \[1, 0\]"):
            sync_ranks(group=permuted, message=RankMessage())
        self.assertEqual(permuted.calls, [])
        ascending = _Group(rank=1, others=[RankMessage()], ranks=[2, 5])
        self.assertEqual(len(sync_ranks(group=ascending, message=RankMessage())), 2)

    def test_the_report_names_every_failing_rank_within_its_bound(self):
        report = self._one_report([RankMessage(error="x" * 10**6), RankMessage()])
        self.assertLess(len(report), coordinator._MAX_ERROR_CHARS + 100)
        report = self._one_report([RankMessage(error="y" * 4000)] * 8)
        self.assertIn("ranks [0, 1, 2, 3, 4, 5, 6, 7]: yyy", report)
        self.assertLess(len(report), 4100)
        messages = [RankMessage(error=f"{rank} " + "z" * 4000) for rank in range(8)]
        report = self._one_report(messages)
        for rank in range(8):
            self.assertIn(f"rank {rank}: {rank} zzz", report)
        self.assertLess(len(report), coordinator._MAX_REPORT_CHARS + 400)


class TestLoadOutcomeVote(CustomTestCase):
    def test_run_and_vote_votes_on_one_step(self):
        from sglang.srt.model_executor.model_runner_components import load_model_utils

        votes = []

        def fake_vote(load_group, error):
            votes.append((load_group, error))
            if error is not None:
                raise RankSyncError(f"rank 0: {error!r}")

        with mock.patch.object(load_model_utils, "vote_load_outcome", fake_vote):
            done = []
            load_model_utils.run_and_vote("g", lambda: done.append("commit"))
            self.assertEqual((done, votes), (["commit"], [("g", None)]))
            with self.assertRaises(RankSyncError):
                load_model_utils.run_and_vote("g", lambda: 1 / 0)


class TestNaiveDistributedTimeout(CustomTestCase):
    """A missing replica in NaiveDistributed times out instead of polling forever."""

    def test_a_missing_replica_times_out(self):
        from sglang.srt.distributed.naive_distributed import NaiveDistributed

        with tempfile.TemporaryDirectory() as rendezvous:
            ranks = {}

            def make(rank):
                ranks[rank] = NaiveDistributed(
                    rank=rank, world_size=2, rendezvous=rendezvous, timeout_s=0.1
                )

            makers = [threading.Thread(target=make, args=(r,)) for r in (0, 1)]
            for t in makers:
                t.start()
            for t in makers:
                t.join(timeout=30)
            with self.assertRaises(TimeoutError):
                ranks[1].all_gather_object("mine")


class _GlooGroup:
    """A real Gloo process group behind the methods of GroupCoordinator a sync uses."""

    def __init__(self, group):
        from sglang.srt.distributed.parallel_state import GroupCoordinator

        self.cpu_group = group
        self.rank_in_group = dist.get_rank(group)
        self.world_size = dist.get_world_size(group)
        self.ranks = list(range(self.world_size))
        self.barrier = types.MethodType(GroupCoordinator.barrier, self)
        self.all_gather_object = types.MethodType(
            GroupCoordinator.all_gather_object, self
        )


def _load_on_a_real_rank(rank, loads, store, outcomes):
    from sglang.srt.model_executor.model_runner_components import load_model_utils

    dist.init_process_group(
        "gloo",
        init_method=f"file://{store}",
        rank=rank,
        world_size=2,
        timeout=datetime.timedelta(seconds=60),
    )
    group = _GlooGroup(dist.group.WORLD)
    execution = types.SimpleNamespace(
        moe=types.SimpleNamespace(elastic_ep_backend=None, is_ep_joiner=False)
    )
    try:
        for fails in loads:

            def load_model(*, model_config, device_config):
                if rank in fails:
                    raise RuntimeError(f"shard of rank {rank} is unreadable")
                return "model"

            try:
                with (
                    mock.patch.object(
                        load_model_utils, "get_exec", return_value=execution
                    ),
                    mock.patch(
                        "sglang.srt.weight_cache.utils.resolve_load_group",
                        lambda requested: group,
                    ),
                ):
                    loaded = load_model_utils._load_and_vote(
                        types.SimpleNamespace(load_model=load_model),
                        load_config=types.SimpleNamespace(load_group=None),
                        model_config=None,
                        device_config=None,
                    )
                outcomes.put((rank, "loaded", loaded))
            except Exception as e:
                outcomes.put((rank, type(e).__name__, str(e)))
    finally:
        dist.destroy_process_group()


class TestTheVoteOnTwoRealRanks(CustomTestCase):
    """Two processes and a Gloo group: a failed rank stops both with one report."""

    def test_a_failed_rank_stops_both_with_the_same_report(self):
        loads = [(), (1,)]
        context = mp.get_context("spawn")
        outcomes = context.Queue()
        with tempfile.TemporaryDirectory() as directory:
            ranks = [
                context.Process(
                    target=_load_on_a_real_rank,
                    args=(rank, loads, f"{directory}/store", outcomes),
                )
                for rank in range(2)
            ]
            for rank in ranks:
                rank.start()
            try:
                got = [outcomes.get(timeout=240) for _ in range(2 * len(loads))]
            finally:
                for rank in ranks:
                    rank.join(timeout=30)
                    if rank.is_alive():
                        rank.kill()
        by_rank = {r: [o[1:] for o in got if o[0] == r] for r in range(2)}
        self.assertEqual(by_rank[0][0], ("loaded", "model"))
        self.assertEqual(by_rank[1][0], ("loaded", "model"))
        (kind0, report0), (kind1, report1) = by_rank[0][1], by_rank[1][1]
        self.assertEqual((kind0, kind1), ("RankSyncError", "RankSyncError"))
        self.assertEqual(report0, report1)
        self.assertIn("shard of rank 1 is unreadable", report0)
        self.assertIn("rank 1", report0)


if __name__ == "__main__":
    unittest.main()
