"""Unit tests for srt/disaggregation/pp_consensus_store."""

import pickle
import time
import unittest
from collections.abc import Callable

import msgspec
import zmq

from sglang.srt.disaggregation.pp_consensus_store import PPConsensusStore
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _MockPPGroup:
    def __init__(self):
        self._obj = None

    def broadcast_object(self, obj, src=0):
        if obj is not None:
            self._obj = obj
        return self._obj


class TestPPConsensusStore(CustomTestCase):
    def _wait_until(self, condition: Callable[[], bool]) -> None:
        now = time.time()
        start = now
        deadline = now + 1
        delay_time = 0.01
        while now < deadline and not condition():
            time.sleep(delay_time)
            now = time.time()
            delay_time *= 2
        self.assertTrue(
            now < deadline, f"Condition not met after {now - start} seconds"
        )

    def test_setitem_replicate_to_rank0(self):
        group = _MockPPGroup()
        store0 = PPConsensusStore(2, 0, group)
        store1 = PPConsensusStore(2, 1, group)
        store0["key"] = 10
        store1["key"] = 11
        self._wait_until(lambda: store0.collect("key") == [10, 11])
        store0.close()
        store1.close()

    def test_collect(self):
        group = _MockPPGroup()
        store0 = PPConsensusStore(3, 0, group)
        store1 = PPConsensusStore(3, 1, group)
        store2 = PPConsensusStore(3, 2, group)
        store0["key"] = 10
        store1["key"] = 11
        store2["key"] = 12
        self._wait_until(lambda: store0.collect("key") == [10, 11, 12])
        store0.close()
        store1.close()
        store2.close()

    def test_wider_stage_ranks_keep_separate_replicas_on_their_pp0_host(self):
        """On a 2/4/2 pipeline two loop ranks replicate to each PP0 rank. A dummy
        sender's early Success must not overwrite the real sender's status, or
        PP0 would release the room while the loop stage is still transferring."""
        from sglang.srt.distributed.pipeline_layout import (
            PipelineLayout,
            UnequalPipelineGroup,
        )

        layout = PipelineLayout((2, 4, 2))
        transport = type("T", (), dict(cpu_group=None, device_group=None))()
        replicas = {
            rank: UnequalPipelineGroup(transport, layout, rank).consensus_replicas()
            for rank in range(8)
        }
        self.assertEqual(replicas[0], (0, [2, 4, 6]))
        self.assertEqual(replicas[1], (1, [3, 5, 7]))
        group = _MockPPGroup()
        host = PPConsensusStore(3, 0, group, replica_id=0, peer_ids=[2, 4, 6])
        loop_sender = PPConsensusStore(3, 1, group, replica_id=2)
        loop_dummy = PPConsensusStore(3, 1, group, replica_id=4)
        coda = PPConsensusStore(3, 2, group, replica_id=6)
        host["room"] = 3
        loop_sender["room"] = 1
        coda["room"] = 3
        loop_dummy["room"] = 3
        self._wait_until(lambda: host.collect("room") == [3, 1, 3, 3])
        for store in (host, loop_sender, loop_dummy, coda):
            store.close()

    def test_int_room_key_round_trip(self):
        group = _MockPPGroup()
        store0 = PPConsensusStore(2, 0, group)
        store1 = PPConsensusStore(2, 1, group)
        room = 1234567890123
        store1[room] = 2
        self._wait_until(lambda: store0.collect(room) == [None, 2])
        store1.pop(room)
        self._wait_until(lambda: store0.collect(room) == [None, None])
        store0.close()
        store1.close()

    def test_unencodable_value_raises_in_caller(self):
        group = _MockPPGroup()
        store0 = PPConsensusStore(2, 0, group)
        store1 = PPConsensusStore(2, 1, group)
        with self.assertRaises(TypeError):
            store1["key"] = object()
        self.assertFalse("key" in store1)
        store0.close()
        store1.close()

    def test_malformed_messages_are_dropped(self):
        """Garbage on the PP0 socket must be dropped; it must never exit the process."""
        group = _MockPPGroup()
        store0 = PPConsensusStore(2, 0, group)
        ctx = zmq.Context()
        peer = ctx.socket(zmq.PUSH)
        peer.connect(store0._socket.getsockopt_string(zmq.LAST_ENDPOINT))
        for raw in (
            b"",
            b"\xc1",  # invalid msgpack
            pickle.dumps((1, 1, "key", 99)),
            msgspec.msgpack.encode({"kind": 1}),
            msgspec.msgpack.encode([1, 0, "key", 99]),  # rank 0 never sends
            msgspec.msgpack.encode([1, 7, "key", 99]),  # rank out of range
            msgspec.msgpack.encode([9, 1, "key", 99]),  # unknown op
            msgspec.msgpack.encode([1, 1, ["key"], 99]),  # bad key type
            msgspec.msgpack.encode([1, 1, "key", "bad"]),  # bad value type
        ):
            peer.send(raw)
        # Same connection, so this lands only after every message above was handled.
        peer.send(msgspec.msgpack.encode([1, 1, "key", 11]))
        self._wait_until(lambda: store0.collect("key") == [None, 11])
        peer.close(linger=0)
        ctx.term()
        store0.close()


if __name__ == "__main__":
    unittest.main()
