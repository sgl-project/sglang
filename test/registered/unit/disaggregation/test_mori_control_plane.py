"""Prefill-side validation of the Mori PD control plane (#57486).

REGISTER and TRANSFER frames arrive on a socket any peer on the network can
reach, so a frame decides how much this rank allocates and where it later
writes KV: the declared descriptor counts, the identity a registration claims,
and the room table are checked before anything is materialized or admitted.
"""

import threading
import unittest
from collections import OrderedDict
from unittest.mock import Mock, patch

import numpy as np

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.mori_stub import mori_stub

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_stub = None


def setUpModule():
    # One stub for the whole module: mock.patch.dict snapshots sys.modules and
    # restores it on stop, so starting and stopping it per class would make the
    # connector import (and register its kernels) a second time.
    global _stub
    _stub = mori_stub()
    if _stub is not None:
        _stub.start()


def tearDownModule():
    if _stub is not None:
        _stub.stop()


def _mori_conn():
    from sglang.srt.disaggregation.mori import conn

    return conn


def _wire_legacy():
    from sglang.srt.disaggregation.mori.wire import legacy

    return legacy


class _EngineDesc:
    def __init__(self, key):
        self.key = key

    @classmethod
    def unpack(cls, blob):
        return cls(blob.decode("ascii"))


class TestMoriRegistration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.conn = _mori_conn()
        cls.wire = _wire_legacy()

    def setUp(self):
        # The stub mori package has no engine descriptor codec.
        patcher = patch.object(self.wire, "EngineDesc", _EngineDesc)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _register_info(self, **overrides):
        fields = dict(
            endpoint="127.0.0.1",
            dst_port=1234,
            engine_key="io-decode-dp0-tp0-pid1-127.0.0.1-0123abcd",
            engine_desc=b"io-decode-dp0-tp0-pid1-127.0.0.1-0123abcd",
            dst_kv_mem_descs=[b"kv"],
            dst_aux_mem_descs=[b"aux"],
            dst_state_mem_descs=[],
            gpu_id=0,
            decode_tp_size=1,
            decode_tp_rank=0,
            dst_kv_item_len=4096,
            dst_state_item_lens=[],
            dst_state_dim_per_tensor=[],
        )
        fields.update(overrides)
        return self.conn.KVArgsRegisterInfo(**fields)

    def _register_frames(self, info):
        return self.wire.encode_register(info)

    def test_descriptor_lists_are_bounded_before_decoding(self):
        """One frame must not decide how many objects this rank builds."""
        limit = self.wire.MAX_REGISTRATION_DESCRIPTORS
        frames = self._register_frames(
            self._register_info(dst_kv_mem_descs=[b"kv"] * (limit + 1))
        )
        with self.assertRaisesRegex(ValueError, "limit"):
            self.wire.parse_to_prefill(frames)

    def test_state_descriptor_lists_are_bounded(self):
        limit = self.wire.MAX_REGISTRATION_DESCRIPTORS
        frames = self._register_frames(
            self._register_info(
                dst_state_mem_descs=[[b"s"] * (limit + 1)],
            )
        )
        with self.assertRaisesRegex(ValueError, "limit"):
            self.wire.parse_to_prefill(frames)

    def test_a_normal_registration_parses(self):
        frames = self._register_frames(self._register_info())
        info = self.wire.parse_to_prefill(frames)
        self.assertEqual(info.endpoint, "127.0.0.1")
        self.assertEqual(info.dst_kv_mem_descs, [b"kv"])

    def test_registration_without_descriptors_is_rejected(self):
        """A peer with nothing to import can neither receive nor acknowledge,
        so it must not occupy the peer table."""
        info = self._register_info(
            dst_kv_mem_descs=[], dst_aux_mem_descs=[], dst_state_mem_descs=[]
        )
        with self.assertRaisesRegex(ValueError, "no memory descriptors"):
            self.conn._check_register_descriptors(info)

    def test_descriptor_counts_are_rechecked_for_every_wire_version(self):
        limit = self.conn.MAX_REGISTRATION_DESCRIPTORS
        info = self._register_info(dst_aux_mem_descs=[b"aux"] * (limit + 1))
        with self.assertRaisesRegex(ValueError, "limit"):
            self.conn._check_register_descriptors(info)

    def test_endpoint_must_match_the_engine_key(self):
        """Prefill sends a room's KV to the endpoint the registration names, so
        the name has to agree with the host the key was minted for."""
        info = self._register_info(
            engine_key="io-decode-dp0-tp0-pid1-10.0.0.8-0123abcd",
            endpoint="10.0.0.9",
        )
        with self.assertRaisesRegex(ValueError, "names host"):
            self.conn._check_register_identity(info)

    def test_matching_endpoint_is_accepted(self):
        self.conn._check_register_identity(self._register_info())

    def test_engine_key_without_a_host_is_still_accepted(self):
        """A key minted by another Mori build has no host to compare, so the
        peer keeps working instead of being refused after an upgrade."""
        self.conn._check_register_identity(
            self._register_info(engine_key="io-decode-tp0-pid1-127.0.0.1-attacker")
        )

    def test_ipv6_endpoint_is_accepted(self):
        self.conn._check_register_identity(
            self._register_info(
                engine_key="io-decode-dp0-tp0-pid1-fe80::1-0123abcd",
                endpoint="fe80::1",
            )
        )


class TestMoriRoomTable(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.conn = _mori_conn()

    def setUp(self):
        self.manager = object.__new__(self.conn.MoriKVManager)
        self.manager.disaggregation_mode = self.conn.DisaggregationMode.PREFILL
        self.manager.transfer_lock = threading.Lock()
        self.manager.request_status = {}
        self.manager.transfer_infos = {}
        self.manager._untracked_rooms = OrderedDict()
        self.manager._on_transfer_info_ready = Mock(return_value=0)

    def _transfer(self, room):
        return self.conn.TransferInfo(
            room=room,
            endpoint="127.0.0.1",
            dst_port=1234,
            engine_key="io-decode-dp0-tp0-pid1-127.0.0.1-0123abcd",
            dst_kv_indices=np.array([1], dtype=np.int32),
            dst_aux_index=-1,
            dst_state_indices=[],
            required_dst_info_num=1,
            is_dummy=False,
        )

    def test_rooms_without_a_sender_are_bounded(self):
        """Metadata for a room that never gets a sender is kept until the sender
        claims it, so a stream of forged rooms must not grow the table."""
        with patch.object(self.conn, "MAX_UNTRACKED_ROOMS", 4):
            for room in range(1, 11):
                self.manager._on_transfer(self._transfer(room))

        self.assertEqual(sorted(self.manager.transfer_infos), [7, 8, 9, 10])
        self.assertEqual(list(self.manager._untracked_rooms), [7, 8, 9, 10])

    def test_a_tracked_room_is_never_dropped(self):
        with patch.object(self.conn, "MAX_UNTRACKED_ROOMS", 2):
            self.manager._on_transfer(self._transfer(1))
            self.manager.request_status[2] = self.conn.KVPoll.Bootstrapping
            for room in range(2, 8):
                self.manager._on_transfer(self._transfer(room))

        self.assertIn(2, self.manager.transfer_infos)
        self.assertEqual(sorted(self.manager.transfer_infos), [2, 6, 7])


if __name__ == "__main__":
    unittest.main()
