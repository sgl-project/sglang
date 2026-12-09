"""Unit tests for srt/distributed/pp_sync_window."""

import os
import queue
import tempfile
import threading
import time
import unittest
from datetime import timedelta
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.distributed import parallel_state
from sglang.srt.distributed.parallel_state import (
    GroupCoordinator,
    host_send,
    track_host_sends,
    wait_host_sends,
)
from sglang.srt.distributed.pp_sync_window import (
    RECEIVE_AHEAD_IDLE_TIMEOUT,
    PPReceiveAhead,
    PPSyncSendWindow,
)
from sglang.srt.environ import envs
from sglang.srt.managers.scheduler_components import profiler_manager
from sglang.srt.managers.scheduler_components.profiler_manager import (
    SchedulerProfilerManager,
)
from sglang.srt.mem_cache.storage.flexkv.flexkv_comm import FlexKVComm
from sglang.srt.observability.profile_utils import ProfileManager
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=60, suite="base-a-test-cpu")


class _FakeWork:
    def __init__(self):
        self.waited = False

    def wait(self):
        self.waited = True


def _round(window: PPSyncSendWindow, sends: int) -> list[_FakeWork]:
    """One scheduler round: open it, then issue this round's sends."""
    window.begin_round()
    works = [_FakeWork() for _ in range(sends)]
    window.add(works)
    return works


class TestPPSyncSendWindow(CustomTestCase):
    """Sends inside the window are never waited on, so a rank is not tied to the
    next rank's progress; sends older than the window are, so the backlog stays
    bounded (the leak #28916 fixed with the single-round drain)."""

    def test_rounds_within_window_are_not_waited(self):
        window = PPSyncSendWindow(rounds=3)
        rounds = [_round(window, sends=2) for _ in range(3)]
        self.assertFalse(any(w.waited for works in rounds for w in works))
        self.assertEqual(len(window), 3)

        _round(window, sends=1)
        self.assertTrue(all(w.waited for w in rounds[0]))
        self.assertFalse(any(w.waited for works in rounds[1:] for w in works))
        self.assertEqual(len(window), 3)

    def test_window_one_is_the_single_round_drain(self):
        window = PPSyncSendWindow(rounds=1)
        first = _round(window, sends=2)
        self.assertFalse(any(w.waited for w in first))

        second = _round(window, sends=1)
        self.assertTrue(all(w.waited for w in first))
        self.assertFalse(any(w.waited for w in second))
        self.assertEqual(len(window), 1)

    def test_non_positive_depth_still_keeps_the_open_round(self):
        """A window of zero rounds would pop the round it just opened and leave
        nowhere to record the sends."""
        window = PPSyncSendWindow(rounds=0)
        first = _round(window, sends=1)
        self.assertFalse(first[0].waited)
        _round(window, sends=1)
        self.assertTrue(first[0].waited)


class _GlooSendWork:
    """A gloo send Work: a second wait blocks until the group's timeout."""

    def __init__(self, fail=False):
        self.waits = 0
        self.fail = fail

    def wait(self, timeout=None):
        assert self.waits == 0, "a gloo send waited twice blocks"
        self.waits += 1
        if self.fail:
            raise RuntimeError("Timed out waiting for send operation to complete")


class TestHostSendsBeforeProfilerStop(CustomTestCase):
    """The profiler stop waits the tracking thread's un-waited sends, each once;
    any later wait of the same send returns at once."""

    def tearDown(self):
        parallel_state._tracked_host_sends = None
        parallel_state._tracking_thread = None

    def test_stop_waits_each_unwaited_send_once_and_the_window_skips_it_later(self):
        untracked = host_send(_GlooSendWork(), torch.zeros(1))
        track_host_sends()
        window = PPSyncSendWindow(rounds=2)
        rounds = []
        for _ in range(3):
            window.begin_round()
            rounds.append(
                [host_send(_GlooSendWork(), torch.zeros(1)) for _ in range(2)]
            )
            window.add(rounds[-1])
        works = [p2p.work for sends in rounds for p2p in sends]
        self.assertEqual([w.waits for w in works], [1, 1, 0, 0, 0, 0])

        wait_host_sends(timedelta(seconds=1))
        self.assertEqual([w.waits for w in works], [1] * 6)
        self.assertEqual(untracked.work.waits, 0)
        for _ in range(3):
            window.begin_round()
        self.assertEqual([w.waits for w in works], [1] * 6)

    def test_stop_waits_flexkv_scatter_sends_and_the_reaper_skips_them_later(self):
        """FlexKV's non-blocking scatters keep their gloo sends un-waited until the
        reaper's backlog limit; a stop must wait them, and the reaper must not again."""
        comm = object.__new__(FlexKVComm)
        comm.__dict__.update(
            world_rank=0,
            _async_works=[],
            _reap_high=FlexKVComm._REAP_HIGH_BASE,
            _reap_calls=0,
            _reap_stuck_total=0,
            _reap_drained_total=0,
            _world_cpu_group=None,
        )
        works = []

        def isend(*args, **kwargs):
            works.append(_GlooSendWork())
            return works[-1]

        track_host_sends()
        with patch.object(dist, "isend", side_effect=isend):
            for i in range(3):
                comm._scatter_group(
                    {"i": i}, [0, 1], is_leader=True, tag=FlexKVComm._TAG_SCATTER
                )
        self.assertEqual([w.waits for w in works], [0] * 6)

        wait_host_sends(timedelta(seconds=1))
        self.assertEqual([w.waits for w in works], [1] * 6)
        comm._reap_high = 0
        comm._reap_completed_async_works()
        self.assertEqual(comm._async_works, [])
        self.assertEqual([w.waits for w in works], [1] * 6)

    def test_only_the_tracking_thread_sends_are_tracked(self):
        tracked = []

        def stage_thread():
            track_host_sends()
            tracked.append(host_send(_GlooSendWork(), torch.zeros(1)))

        thread = threading.Thread(target=stage_thread)
        thread.start()
        thread.join()
        other = host_send(_GlooSendWork(), torch.zeros(1))
        wait_host_sends(timedelta(seconds=1))
        self.assertEqual((tracked[0].work.waits, other.work.waits), (1, 0))

    def test_a_peer_that_never_receives_fails_the_stop_and_leaves_no_tracking(self):
        track_host_sends()
        send = host_send(_GlooSendWork(fail=True), torch.zeros(1))
        with self.assertRaisesRegex(RuntimeError, "were not received"):
            wait_host_sends(timedelta(seconds=1))
        self.assertFalse(send.waited)
        self.assertIsNone(parallel_state._tracked_host_sends)

        manager = object.__new__(SchedulerProfilerManager)
        manager.__dict__.update(
            profile_in_progress=True,
            torch_profiler=Mock(),
            torch_profiler_output_dir=Path(tempfile.mkdtemp()),
            profile_prefix=None,
        )
        profiler = manager.torch_profiler
        with (
            published_topology(),
            envs.SGLANG_PROFILE_V2.override(False),
            patch.object(
                profiler_manager, "wait_host_sends", side_effect=RuntimeError("gone")
            ),
            self.assertRaises(RuntimeError),
        ):
            manager._stop_profile()
        profiler.stop.assert_not_called()
        self.assertFalse(manager.profile_in_progress)
        self.assertIsNone(manager.torch_profiler)

        # SGLANG_PROFILE_V2: a failed stop leaves no capture behind either.
        with published_topology():
            v2 = ProfileManager(cpu_group=None)
        v2.profiler = Mock(stop=Mock(side_effect=RuntimeError("gone")))
        v2.profiler_kwargs = {"output_dir": "unused"}
        with self.assertRaises(RuntimeError):
            v2._do_stop()
        self.assertIsNone(v2.profiler)

    def test_only_pp_loops_defer_the_step_predicate_to_the_iteration_boundary(self):
        for at_boundary in (False, True):
            manager = object.__new__(SchedulerProfilerManager)
            manager.at_boundary = at_boundary
            manager._boundary_batch = None
            manager._run_profile_predicate = Mock()
            batch = SimpleNamespace()

            manager._profile_batch_predicate(batch)
            self.assertEqual(
                manager._run_profile_predicate.call_count, 0 if at_boundary else 1
            )
            manager.run_at_boundary()
            manager._run_profile_predicate.assert_called_once_with(batch)


def _wait_until(predicate, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("timed out")
        time.sleep(0.001)


class TestPPReceiveAhead(CustomTestCase):
    """The thread posts the channel's receives ahead of the scheduler, in order
    and at most ``depth`` ahead; a failed receive fails every later pop."""

    def test_pops_in_receive_order_and_receives_at_most_depth_ahead(self):
        calls = []

        def recv_one():
            calls.append(len(calls))
            return calls[-1]

        receiver = PPReceiveAhead(recv_one=recv_one, depth=2, name="t-recv")
        _wait_until(lambda: receiver._queue.qsize() == 2)
        # Both permits are taken: a third receive waits for a pop.
        self.assertEqual(len(calls), 2)
        self.assertEqual(receiver.pop(), 0)
        _wait_until(lambda: len(calls) == 3)
        self.assertEqual([receiver.pop() for _ in range(4)], [1, 2, 3, 4])
        receiver.close()

    def test_a_failed_receive_fails_this_and_every_later_pop(self):
        messages = iter([0])

        def recv_one():
            return next(messages)

        receiver = PPReceiveAhead(recv_one=recv_one, depth=4, name="t-recv-fail")
        self.assertEqual(receiver.pop(), 0)
        for _ in range(2):
            with self.assertRaises(RuntimeError) as ctx:
                receiver.pop()
            self.assertIsInstance(ctx.exception.__cause__, StopIteration)

    def test_close_stops_posting_receives_and_fails_later_pops(self):
        calls = []

        def recv_one():
            calls.append(len(calls))
            return calls[-1]

        receiver = PPReceiveAhead(recv_one=recv_one, depth=1, name="t-recv-close")
        self.assertEqual(receiver.pop(), 0)
        # The pop's permit lets the thread receive one more, then it waits.
        _wait_until(lambda: receiver._queue.qsize() == 1)
        receiver.close()
        receiver._thread.join(timeout=10)
        self.assertFalse(receiver._thread.is_alive())
        self.assertEqual(len(calls), 2)
        with self.assertRaises(RuntimeError):
            receiver.pop()

    def test_a_pop_waits_no_longer_than_its_timeout(self):
        """A sender that is alive but sends nothing: the pop raises and names the
        channel; the receive stays posted, and a message in time is returned."""
        messages = queue.Queue()
        receiver = PPReceiveAhead(
            recv_one=messages.get,
            depth=1,
            name="t-recv-stalled",
            pop_timeout=timedelta(seconds=0.5),
        )
        messages.put("in time")
        self.assertEqual(receiver.pop(), "in time")
        started = time.monotonic()
        with self.assertRaises(TimeoutError) as ctx:
            receiver.pop()
        self.assertGreaterEqual(time.monotonic() - started, 0.5)
        self.assertIn("t-recv-stalled", str(ctx.exception))
        messages.put("late")
        self.assertEqual(receiver.pop(), "late")
        receiver.close()


def _receive_ahead_worker(rank, store_path, rounds):
    store = dist.FileStore(store_path, 2)
    dist.init_process_group(
        "gloo", store=store, rank=rank, world_size=2, timeout=timedelta(seconds=60)
    )
    group = object.__new__(GroupCoordinator)
    group.__dict__.update(
        rank=rank,
        rank_in_group=rank,
        ranks=[0, 1],
        world_size=2,
        cpu_group=dist.group.WORLD,
        device_group=dist.group.WORLD,
    )

    def message(i):
        return {"lens": torch.arange(i, i + 4), "odd": torch.full((3,), i), "seq": i}

    depth = 2
    if rank == 0:
        works = []
        # `depth` more than the receiver pops: its thread runs that far ahead.
        for i in range(rounds + depth):
            works += group.send_tensor_dict(message(i), dst=1, async_send=True)
        assert [group.recv_object(src=1) for _ in range(rounds)] == list(range(rounds))
        for work in works:
            work.wait()
    else:
        receiver = PPReceiveAhead(
            recv_one=lambda: group.recv_tensor_dict_host_part(src=0),
            depth=depth,
            name="t-recv-gloo",
        )
        works = []
        for i in range(rounds):
            # The scheduler thread sends on the group the receive thread reads.
            works += group.send_object(i, dst=0, async_send=True)
            got = group.recv_tensor_dict(src=0, host_part=receiver.pop())
            want = message(i)
            assert got.keys() == want.keys() and got["seq"] == i
            assert torch.equal(got["lens"], want["lens"])
            assert torch.equal(got["odd"], want["odd"])
        # The thread takes the extra messages, then waits for a permit: no receive
        # is left posted when the channel closes.
        _wait_until(lambda: receiver._queue.qsize() == depth)
        receiver.close()
        receiver._thread.join(timeout=30)
        assert not receiver._thread.is_alive()
        for work in works:
            work.wait()
    dist.barrier()
    dist.destroy_process_group()


class TestPPReceiveAheadOnGloo(CustomTestCase):
    def test_receives_ahead_while_the_scheduler_thread_sends_on_the_group(self):
        """Rank 1's thread receives tensor dicts on a gloo group while its main
        thread sends on the same group; messages arrive whole and in order."""
        with tempfile.TemporaryDirectory() as tmp:
            mp.spawn(
                _receive_ahead_worker,
                args=(os.path.join(tmp, "store"), 20),
                nprocs=2,
                join=True,
            )


def _retire(receiver, group, peer, tensor_dict=False):
    """A process must not exit with a receive posted: the peer sends one message
    more than the loop pops, which leaves the thread waiting for a permit."""
    if tensor_dict:
        works = group.send_tensor_dict({"end": 1}, dst=peer, async_send=True)
    else:
        works = group.send_object("end", dst=peer, async_send=True)
    _wait_until(lambda: receiver._queue.qsize() == 1)
    receiver.close()
    receiver._thread.join(timeout=30)
    assert not receiver._thread.is_alive()
    return works


def _posted_receive_worker(rank, store_path, case):
    dist.init_process_group(
        "gloo",
        store=dist.FileStore(store_path, 2),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=2 if case == "idle" else 30),
    )
    group = object.__new__(GroupCoordinator)
    group.__dict__.update(
        rank=rank,
        rank_in_group=rank,
        ranks=[0, 1],
        world_size=2,
        cpu_group=dist.group.WORLD,
        device_group=dist.group.WORLD,
    )
    peer = 1 - rank

    def receive_ahead(**recv_kwargs):
        return PPReceiveAhead(
            recv_one=lambda: group.recv_object(src=peer, **recv_kwargs),
            depth=1,
            name=f"t-{case}",
        )

    if case == "collectives":
        # The thread's receive stays posted, on tag 0, through all of this.
        receiver = receive_ahead()
        time.sleep(0.3)
        for i in range(20):
            flags = torch.tensor([rank + i])
            dist.all_reduce(flags, op=dist.ReduceOp.MIN)
            votes = [None, None]
            dist.all_gather_object(votes, (rank, i))
            assert flags.item() == i and votes == [(0, i), (1, i)]
        dist.barrier()
        # Another tag of the same source is its own stream.
        works = group.send_object(("verdict", rank), dst=peer, async_send=True, tag=1)
        assert group.recv_object(src=peer, tag=1) == ("verdict", peer)
        assert not receiver.ready()
        works += group.send_object(("relay", rank), dst=peer, async_send=True)
        assert receiver.pop() == ("relay", peer)
        works += _retire(receiver, group, peer)
    elif case == "profiler":
        # A torch profiler records the gloo receives of the thread that started it
        # only: the receive thread's stay out, whether it started before or under it.
        works = []
        for early in (True, False):
            if early:
                receiver = receive_ahead()
            profiler = torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU]
            )
            profiler.start()
            if not early:
                receiver = receive_ahead()
            own = group.send_object("own", dst=peer, async_send=True, tag=1)
            assert group.recv_object(src=peer, tag=1) == "own"
            # The thread receives one message whole under the profiler, then
            # leaves its next receive posted.
            own += group.send_object("under", dst=peer, async_send=True)
            assert receiver.pop() == "under"
            # This thread's sends are recorded: they end before the stop.
            for work in own:
                work.wait()
            time.sleep(0.2)
            profiler.stop()
            recvs = [e for e in profiler.events() if e.name == "gloo:recv"]
            # The size and the object of this thread's tag-1 message.
            assert len(recvs) == 2 and len({e.thread for e in recvs}) == 1, recvs
            works += group.send_object("late", dst=peer, async_send=True)
            assert receiver.pop() == "late"
            works += _retire(receiver, group, peer)
    elif case == "idle":
        # Idle for longer than the group's timeout, then used again, on the path
        # the tensor dict thread runs.
        receiver = PPReceiveAhead(
            recv_one=partial(
                group.recv_tensor_dict_host_part,
                src=peer,
                idle_timeout=RECEIVE_AHEAD_IDLE_TIMEOUT,
            ),
            depth=1,
            name="t-idle",
        )
        time.sleep(5)
        works = group.send_tensor_dict(
            {"after": torch.tensor([rank])}, dst=peer, async_send=True
        )
        received = group.recv_tensor_dict(src=peer, host_part=receiver.pop())
        assert received["after"].item() == peer
        works += _retire(receiver, group, peer, tensor_dict=True)
    elif case == "sender gone":
        if rank == 0:
            return
        receiver = receive_ahead(idle_timeout=RECEIVE_AHEAD_IDLE_TIMEOUT)
        started = time.monotonic()
        try:
            receiver.pop()
        except RuntimeError as exc:
            assert "failed" in str(exc), exc
            assert time.monotonic() - started < 20
            return
        raise AssertionError("pop returned without a sender")
    for work in works:
        work.wait()
    dist.barrier()
    dist.destroy_process_group()


class TestPostedReceiveOnGloo(CustomTestCase):
    """What a receive that a thread keeps posted on a gloo group leaves alone."""

    def _run(self, case):
        with tempfile.TemporaryDirectory() as tmp:
            mp.spawn(
                _posted_receive_worker,
                args=(os.path.join(tmp, "store"), case),
                nprocs=2,
                join=True,
            )

    def test_collectives_and_other_tags_pass_a_posted_receive(self):
        """The PP loop's votes are collectives on the group whose tag-0 channel a
        thread holds a receive on; verdicts use another tag of the same source."""
        self._run("collectives")

    def test_the_thread_receives_outside_the_torch_profiler(self):
        """The thread's receives, finished or still posted at the stop, record
        nothing in the profiler, so the stop has nothing of theirs to wait for."""
        self._run("profiler")

    def test_an_idle_channel_outlasts_the_group_timeout(self):
        """Tensor dicts stop while no batch runs. A posted receive that waited
        with the group's timeout would fail and close the group."""
        self._run("idle")

    def test_a_sender_that_exits_fails_the_pop(self):
        self._run("sender gone")


if __name__ == "__main__":
    unittest.main()
