"""Unit tests for srt/distributed/pp_sync_window."""

import os
import queue
import tempfile
import time
import unittest
from collections import deque
from datetime import timedelta
from functools import partial
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.disaggregation.utils import pp_sync_polls
from sglang.srt.distributed.communication_tags import P2PTag
from sglang.srt.distributed.parallel_state import GroupCoordinator
from sglang.srt.distributed.pp_sync_window import (
    RECEIVE_AHEAD_IDLE_TIMEOUT,
    PPReceiveAhead,
    PPSyncSendWindow,
)
from sglang.srt.mem_cache.storage.flexkv.flexkv_comm import FlexKVComm
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.utils.process_group import point_to_point_pyobj
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=80, suite="base-a-test-cpu")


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


def _isend_opening_a_record_function(*args, **kwargs):
    # Recorded by a running profiler only while this thread's RecordFunctions are on.
    with torch.profiler.record_function("isend"):
        return _FakeWork()


class TestHostSendsOutsideProfiler(CustomTestCase):
    def test_async_host_sends_open_no_record_function(self):
        """The PP relays, FlexKV's non-blocking scatters and HiCache's PP sync keep
        their gloo sends un-waited for a while; under the profiler they must open no
        RecordFunction, whose end in wait() would land after the profiler stopped."""
        group = object.__new__(GroupCoordinator)
        group.__dict__.update(
            rank=0,
            rank_in_group=0,
            ranks=[0, 1],
            world_size=2,
            cpu_group=None,
            device_group=None,
        )
        flexkv = object.__new__(FlexKVComm)
        flexkv.__dict__.update(
            world_rank=0,
            _async_works=[],
            _reap_high=FlexKVComm._REAP_HIGH_BASE,
            _world_cpu_group=None,
        )
        hicache = object.__new__(UnifiedRadixCache)
        hicache.__dict__.update(
            pp_size=2, pp_rank=0, pp_group=object(), work_rounds=deque([[]])
        )
        with (
            patch.object(dist, "isend", side_effect=_isend_opening_a_record_function),
            torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU]
            ) as profiler,
        ):
            for i in range(3):
                flexkv._scatter_group(
                    {"i": i}, [0, 1], is_leader=True, tag=FlexKVComm._TAG_SCATTER
                )
                hicache._pp_sync(torch.tensor([i]))
            # send_object (the metadata), a CPU tensor of send_tensor_dict, and
            # point_to_point_pyobj.
            works = group.send_tensor_dict(
                {"seq_lens": torch.zeros(2), "seq": 1}, dst=1, async_send=True
            )
            works += point_to_point_pyobj([1, 2], 0, None, 0, 1, async_send=True)
            # The control: a plain isend under the same profiler is recorded.
            dist.isend(torch.zeros(1), 1)
        self.assertEqual([e.name for e in profiler.events()].count("isend"), 1)
        self.assertEqual(
            (len(works), len(flexkv._async_works), len(hicache.work_rounds[-1])),
            (5, 6, 3),
        )


def _poll_relay_worker(rank, store_path):
    """Rank 0 profiles the PD poll relay and stops the profiler with 63 rounds of
    sends un-waited; the relay then keeps going on both ranks."""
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
    window = PPSyncSendWindow(rounds=64)
    if rank == 0:
        profiler = torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU]
        )
        profiler.start()
    for i in range(160):
        polls = [i % 5] * 16 if rank == 0 else None
        tag = P2PTag.DISAGG_BOOTSTRAP_PP_SYNC
        assert pp_sync_polls(polls, group, rank, 2, window, tag) == [i % 5] * 16
        if i == 80 and rank == 0:
            # The control: a plain gloo send under the profiler is recorded.
            dist.isend(torch.zeros(1), 1, tag=1).wait()
            profiler.stop()
            # 81 rounds of relay sends ran under the profiler, 63 un-waited.
            sends = [e.name for e in profiler.events()].count("gloo:send")
            assert sends == 1, sends
        elif i == 80:
            dist.recv(torch.zeros(1), 0, tag=1)
    for _ in range(64):
        window.begin_round()
    dist.barrier()
    dist.destroy_process_group()


class TestHostSendsOutsideProfilerOnGloo(CustomTestCase):
    def test_poll_relay_sends_open_no_record_function(self):
        """The poll relay keeps pp_size + depth rounds of gloo sends un-waited. None
        of them may open a RecordFunction under the profiler, or its end lands after
        the stop; a plain gloo send under the same profiler is recorded."""
        with tempfile.TemporaryDirectory() as tmp:
            mp.spawn(
                _poll_relay_worker,
                args=(os.path.join(tmp, "store"),),
                nprocs=2,
                join=True,
            )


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
            time.sleep(0.2)
            profiler.stop()
            recvs = [e for e in profiler.events() if e.name == "gloo:recv"]
            # The size and the object of this thread's tag-1 message.
            assert len(recvs) == 2 and len({e.thread for e in recvs}) == 1, recvs
            works += own + group.send_object("late", dst=peer, async_send=True)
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
