"""CPU tests for the vote of snapshot loading (weight_cache/coordinator.py)."""

import datetime
import tempfile
import threading
import types
import unittest
from unittest import mock

import msgspec
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.weight_cache import coordinator
from sglang.srt.weight_cache.coordinator import Ballot, VoteError, vote
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=150, suite="base-a-test-cpu")


class _Group:
    """The parts of a GroupCoordinator a vote uses. ``others`` is what the peers
    pass to their own vote, in rank order; ``arrives`` replaces what the gather
    brings from them."""

    def __init__(self, *, rank, others, arrives=None, cpu_group=object(), ranks=None):
        self.rank_in_group = rank
        self.world_size = len(others) + 1
        self.ranks = list(range(self.world_size)) if ranks is None else ranks
        self.cpu_group = cpu_group
        self._arrives = (
            [coordinator._cast(b) for b in others] if arrives is None else arrives
        )
        self.calls = []

    def barrier(self):
        self.calls.append("barrier")

    def all_gather_object(self, obj):
        self.calls.append("gather")
        gathered = list(self._arrives)
        gathered.insert(self.rank_in_group, obj)
        return gathered


def _vote_on_every_rank(ballots):
    """What each rank gets, or the report it raises, when the ranks cast ``ballots``."""
    outcomes = []
    for rank, mine in enumerate(ballots):
        others = ballots[:rank] + ballots[rank + 1 :]
        try:
            outcomes.append(vote(group=_Group(rank=rank, others=others), ballot=mine))
        except VoteError as e:
            outcomes.append(str(e))
    return outcomes


class TestVote(CustomTestCase):
    def _one_report(self, ballots):
        reports = _vote_on_every_rank(ballots)
        self.assertIsInstance(reports[0], str)
        self.assertEqual(reports, [reports[0]] * len(ballots))
        return reports[0]

    def test_one_rank_votes_without_a_collective(self):
        ballot = Ballot(agree=b"a", payload=b"p")
        alone = _Group(rank=0, others=[])
        for group in (None, alone):
            self.assertEqual(vote(group=group, ballot=ballot), [ballot])
            for error in ("boom", ""):
                with self.assertRaisesRegex(VoteError, f"rank 0: {error}"):
                    vote(group=group, ballot=Ballot(error=error))
        self.assertEqual(alone.calls, [])

    def test_every_rank_gets_the_ballots_in_rank_order(self):
        for ranks in (2, 3):
            ballots = [
                Ballot(agree=b"same", payload=bytes([rank]) * (48 if rank == 0 else 32))
                for rank in range(ranks)
            ]
            self.assertEqual(_vote_on_every_rank(ballots), [ballots] * ranks)

    def test_barrier_comes_before_the_gather(self):
        group = _Group(rank=1, others=[Ballot()])
        vote(group=group, ballot=Ballot())
        self.assertEqual(group.calls, ["barrier", "gather"])

    def test_an_error_on_any_rank_fails_every_rank_with_one_report(self):
        report = self._one_report(
            [Ballot(agree=b"x"), Ballot(error="no snapshot"), Ballot(agree=b"x")]
        )
        self.assertTrue(report.startswith("3 rank(s) voted and cannot go on"), report)
        self.assertIn("rank 1: no snapshot", report)
        self.assertNotIn("disagree", report)
        self.assertIn(
            "rank 0: leader", self._one_report([Ballot(error="leader"), Ballot()])
        )
        report = self._one_report([Ballot(error="e0"), Ballot(error="e1")])
        self.assertIn("rank 0: e0; rank 1: e1", report)

    def test_different_agree_values_fail_every_rank_with_one_report(self):
        same_start = b"\x92\xd9\x40" + b"f" * 64
        report = self._one_report(
            [Ballot(agree=same_start + b"hit"), Ballot(agree=same_start + b"miss")]
        )
        self.assertIn("rank 0 hold 70 bytes with digest ", report)
        self.assertIn("rank 1 hold 71 bytes with digest ", report)
        report = self._one_report(
            [Ballot(agree=b"\x01"), Ballot(agree=b"\x02"), Ballot(agree=b"\x01")]
        )
        first, second = report.split("ranks [0, 2] hold ")[1].split("; rank 1 hold ")
        self.assertNotEqual(first, second)

    def test_a_failed_rank_is_not_compared(self):
        # Its agree value was never made: only the ranks that can go on are compared.
        report = self._one_report(
            [Ballot(agree=b"x"), Ballot(error="e1"), Ballot(error="e2")]
        )
        self.assertIn("rank 1: e1; rank 2: e2", report)
        self.assertNotIn("disagree", report)

    def test_errors_and_disagreement_are_both_reported_on_every_rank(self):
        report = self._one_report(
            [Ballot(agree=b"\x01"), Ballot(agree=b""), Ballot(error="e")]
        )
        self.assertIn("rank 2: e", report)
        self.assertIn("rank 1 hold 0 bytes", report)

    def test_a_ballot_that_cannot_be_sent_is_cast_as_that_ranks_error(self):
        too_big = Ballot(payload=bytes(coordinator._MAX_BALLOT_BYTES))
        cases = (
            Ballot(payload=object()),
            Ballot(error=4),
            too_big,
            "not a ballot",
        )
        for bad in cases:
            report = self._one_report([Ballot(), bad])
            self.assertIn("rank 1: this rank's ballot cannot be cast", report)
            with self.assertRaisesRegex(VoteError, "rank 0: this rank's ballot"):
                vote(group=None, ballot=bad)
        # Text that UTF-8 cannot carry is escaped, not dropped.
        report = self._one_report([Ballot(error="bad \ud800")])
        self.assertIn("rank 0: bad \\ud800", report)

    def test_a_gathered_ballot_it_cannot_read_is_that_ranks_error(self):
        good = coordinator._cast(Ballot())
        wire = msgspec.msgpack.decode(good)
        unreadable_ballots = (
            b"\xc1",
            None,
            msgspec.msgpack.encode({}),  # a veto under other names would read as a yes
            msgspec.msgpack.encode(dict(wire, agree=3)),
            msgspec.msgpack.encode(dict(wire, unexpected="fail")),
            msgspec.msgpack.encode({k: v for k, v in wire.items() if k != "error"}),
            msgspec.msgpack.encode(dict(wire, payload=bytes(1 << 20))),
            bytearray(good),
        )
        for unreadable in unreadable_ballots:
            group = _Group(rank=0, others=[None, None], arrives=[good, unreadable])
            with self.assertRaisesRegex(VoteError, "rank 2: its ballot cannot be read"):
                vote(group=group, ballot=Ballot())

    def test_a_failed_gather_is_not_a_vote(self):
        class Broken(_Group):
            def all_gather_object(self, obj):
                raise RuntimeError("connection closed by peer")

        with self.assertRaisesRegex(RuntimeError, "connection closed by peer"):
            vote(group=Broken(rank=0, others=[Ballot()]), ballot=Ballot())

    def test_a_group_without_its_process_group_does_not_vote(self):
        destroyed = _Group(rank=0, others=[Ballot()], cpu_group=None)
        with self.assertRaisesRegex(VoteError, "no CPU process group"):
            vote(group=destroyed, ballot=Ballot())
        self.assertEqual(destroyed.calls, [])

    def test_a_group_whose_ranks_are_not_ascending_does_not_vote(self):
        # Its process group returns the ballots in another order than its ranks.
        permuted = _Group(rank=0, others=[Ballot()], ranks=[1, 0])
        with self.assertRaisesRegex(VoteError, r"not in ascending order: \[1, 0\]"):
            vote(group=permuted, ballot=Ballot())
        self.assertEqual(permuted.calls, [])
        ascending = _Group(rank=1, others=[Ballot()], ranks=[2, 5])
        self.assertEqual(len(vote(group=ascending, ballot=Ballot())), 2)

    def test_the_report_names_every_failing_rank_within_its_bound(self):
        report = self._one_report([Ballot(error="x" * 10**6), Ballot()])
        self.assertLess(len(report), coordinator._MAX_ERROR_CHARS + 100)
        report = self._one_report([Ballot(error="y" * 4000)] * 8)
        self.assertIn("ranks [0, 1, 2, 3, 4, 5, 6, 7]: yyy", report)
        self.assertLess(len(report), 4100)
        ballots = [Ballot(error=f"{rank} " + "z" * 4000) for rank in range(8)]
        report = self._one_report(ballots)
        for rank in range(8):
            self.assertIn(f"rank {rank}: {rank} zzz", report)
        self.assertLess(len(report), coordinator._MAX_REPORT_CHARS + 400)


class TestTheVoteAfterTheLoad(CustomTestCase):
    """#50943 C1: every rank of a load votes on its outcome right after it,
    whatever loaded it, before any collective that follows."""

    def _on_rank(self, rank, others, load, backend=None):
        from sglang.srt.model_executor.model_runner_components import load_model_utils

        group = _Group(rank=rank, others=others)
        execution = types.SimpleNamespace(
            moe=types.SimpleNamespace(elastic_ep_backend=backend, is_ep_joiner=False)
        )
        load_group = object()

        def resolve(requested):
            self.assertIs(requested, load_group)  # the load's group, not TP's
            return group

        def load_model(*, model_config, device_config):
            return load()

        with (
            mock.patch.object(load_model_utils, "get_exec", return_value=execution),
            mock.patch(
                "sglang.srt.weight_cache.snapshot_loader.resolve_load_group", resolve
            ),
        ):
            try:
                result = load_model_utils._load_and_vote(
                    types.SimpleNamespace(load_model=load_model),
                    load_config=types.SimpleNamespace(load_group=load_group),
                    model_config=None,
                    device_config=None,
                )
            except Exception as e:
                result = e
        return result, group.calls

    @staticmethod
    def _failing(error):
        def load():
            raise error

        return load

    def test_a_failed_raw_load_stops_every_rank_with_one_report(self):
        error = RuntimeError("CUDA out of memory")
        on_failed, failed_calls = self._on_rank(1, [Ballot()], self._failing(error))
        on_peer, calls = self._on_rank(0, [Ballot(error=repr(error))], lambda: object())
        self.assertIsInstance(on_failed, VoteError)
        self.assertIs(on_failed.__cause__, error)
        self.assertEqual(str(on_failed), str(on_peer))
        self.assertIn("CUDA out of memory", str(on_peer))
        self.assertEqual(failed_calls, ["barrier", "gather"])
        self.assertEqual(calls, ["barrier", "gather"])

    def test_a_raw_load_votes_right_after_it(self):
        model = object()
        loaded, calls = self._on_rank(0, [Ballot()], lambda: model)
        self.assertIs(loaded, model)
        self.assertEqual(calls, ["barrier", "gather"])

    def test_mooncake_keeps_its_own_barrier(self):
        error = RuntimeError("CUDA out of memory")
        raised, calls = self._on_rank(
            1, [Ballot()], self._failing(error), backend="mooncake"
        )
        self.assertIs(raised, error)
        self.assertEqual(calls, [])

    def test_run_and_vote_votes_on_one_step(self):
        from sglang.srt.model_executor.model_runner_components import load_model_utils

        votes = []

        def fake_vote(load_group, error):
            votes.append((load_group, error))
            if error is not None:
                raise VoteError(f"rank 0: {error!r}")

        with mock.patch.object(load_model_utils, "vote_load_outcome", fake_vote):
            done = []
            load_model_utils.run_and_vote("g", lambda: done.append("commit"))
            self.assertEqual((done, votes), (["commit"], [("g", None)]))
            with self.assertRaises(VoteError):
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
    """A real Gloo process group behind the methods of GroupCoordinator a vote uses."""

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
    """One rank of two that make ``loads`` together, one after the other (each
    names the ranks whose load fails); reports what load_model_utils gave it."""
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
                        "sglang.srt.weight_cache.snapshot_loader.resolve_load_group",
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
    """Two processes and a Gloo group, as an engine's ranks have: the vote that
    follows a raw load, not a stand-in for it."""

    def test_a_failed_rank_stops_both_with_the_same_report(self):
        loads = [(), (1,)]  # every rank loads; then rank 1 fails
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
        self.assertEqual((kind0, kind1), ("VoteError", "VoteError"))
        self.assertEqual(report0, report1)
        self.assertIn("shard of rank 1 is unreadable", report0)
        self.assertIn("rank 1", report0)


if __name__ == "__main__":
    unittest.main()
