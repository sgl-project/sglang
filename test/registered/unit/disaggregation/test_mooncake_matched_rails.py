"""CPU checks for PP4 prefill writes across two rail-isolated TP4 replicas."""

import os
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np

from sglang.srt.distributed.device_communicators import mooncake_transfer_engine as mc
from sglang.srt.distributed.device_communicators.kv_transfer_engine import (
    TransferIntent,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

DEVICES = "ionic_4,ionic_5,ionic_6,ionic_7"


class TestMatchedRailTransferEngine(unittest.TestCase):
    def setUp(self):
        self.rails = {}
        transport = patch.dict(
            os.environ,
            MC_FORCE_TCP="0",
            MOONCAKE_PROTOCOL="rdma",
            ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE="0",
        )
        transport.start()
        self.addCleanup(transport.stop)

        def make_engine(hostname, gpu_id, ib_device):
            self.assertEqual((hostname, gpu_id), ("prefill", 2))
            self.assertNotIn(ib_device, self.rails)
            rail = Mock(spec=mc.KVTransferEngine)
            rail.session_id = f"prefill:{15000 + len(self.rails)}"
            rail.get_session_id.return_value = rail.session_id
            rail.ib_device = ib_device
            rail.get_ib_device.return_value = ib_device
            rail.batch_deregister.return_value = 0
            self.rails[ib_device] = rail
            return rail

        factory = patch.object(mc, "MooncakeTransferEngine", side_effect=make_engine)
        factory.start()
        self.addCleanup(factory.stop)
        self.engine = mc.MatchedRailTransferEngine(
            hostname="prefill", gpu_id=2, ib_device=DEVICES
        )
        self.assertCountEqual(self.rails, DEVICES.split(","))

    def test_devices_must_be_distinct_and_complete(self):
        for bad in ("ionic_4", "a,b,c,c", "a,,c,d", "a,b,c,d,e"):
            with self.subTest(devices=bad), self.assertRaises(ValueError):
                mc.MatchedRailTransferEngine("prefill", 2, bad)
        with patch.dict(os.environ, MC_FORCE_TCP="1"), self.assertRaises(ValueError):
            mc.MatchedRailTransferEngine("prefill", 2, DEVICES)

    def test_both_replicas_route_by_decode_tp_rank(self):
        # Decode replicas advertise local TP ranks 0..3 regardless of base_gpu_id.
        sessions = {
            f"decode:{16000 + replica * 4 + rank}": rank
            for replica in range(2)
            for rank in range(4)
        }
        for session, rank in sessions.items():
            self.engine.bind_peer(session, rank, 4)
        for session, rank in sessions.items():
            with self.subTest(session=session, rank=rank):
                self.engine.bind_peer(session, rank, 4)  # repeated registration
                rail = self.rails[f"ionic_{4 + rank}"]
                rail.batch_transfer_sync.side_effect = [-7, 0]
                rail.send_probe.return_value = -1
                self.assertEqual(
                    self.engine.batch_transfer_sync(
                        session, [64], [128], [32], intent=TransferIntent.FOREGROUND
                    ),
                    -7,
                )
                self.assertEqual(self.engine.transfer_sync(session, 16, 48, 8), 0)
                self.assertEqual(self.engine.send_probe(session), -1)
                self.assertEqual(
                    rail.batch_transfer_sync.call_args_list,
                    [
                        call(session, [64], [128], [32], TransferIntent.FOREGROUND),
                        call(session, [16], [48], [8], None),
                    ],
                )
                rail.send_probe.assert_called_once_with(session)
                for other in self.rails.values():
                    if other is not rail:
                        other.batch_transfer_sync.assert_not_called()
                        other.send_probe.assert_not_called()
                    other.reset_mock()

    def test_array_writes_take_the_peer_rail(self):
        self.engine.bind_peer("decode:16002", 2, 4)
        arrays = [np.array([value], dtype=np.uint64) for value in (64, 128, 32)]
        self.rails["ionic_6"].batch_transfer_sync_arrays.return_value = -7
        self.assertEqual(
            self.engine.batch_transfer_sync_arrays(
                "decode:16002", *arrays, TransferIntent.FOREGROUND
            ),
            -7,
        )
        for name, rail in self.rails.items():
            self.assertEqual(
                rail.batch_transfer_sync_arrays.call_args_list,
                [call("decode:16002", *arrays, TransferIntent.FOREGROUND)]
                if name == "ionic_6"
                else [],
            )

    def test_regions_are_visible_to_every_rail(self):
        ptrs, lengths = [64, 128], [16, 32]
        self.engine.batch_register(ptrs, lengths)
        self.assertEqual(self.engine.batch_deregister(ptrs), 0)
        self.engine.register(256, 64)
        self.engine.deregister(256)
        for rail in self.rails.values():
            self.assertEqual(
                rail.batch_register.call_args_list,
                [call(ptrs, lengths), call([256], [64])],
            )
            self.assertEqual(
                rail.batch_deregister.call_args_list, [call(ptrs), call([256])]
            )

    def test_partial_registration_rolls_back_only_registered_rails(self):
        self.rails["ionic_6"].batch_register.side_effect = RuntimeError("MR limit")
        with self.assertRaisesRegex(RuntimeError, "MR limit"):
            self.engine.batch_register([64], [32])
        for name in ("ionic_4", "ionic_5"):
            self.rails[name].batch_deregister.assert_called_once_with([64])
        self.rails["ionic_6"].batch_deregister.assert_not_called()
        self.rails["ionic_7"].batch_register.assert_not_called()
        self.rails["ionic_7"].batch_deregister.assert_not_called()

    def test_invalid_or_conflicting_binding_never_redirects_writes(self):
        for rank, size in ((-1, 4), (4, 4), (0, 2), (0, 8)):
            with self.subTest(rank=rank, size=size), self.assertRaises(ValueError):
                self.engine.bind_peer("unknown", rank, size)
        with self.assertRaises(RuntimeError):
            self.engine.batch_transfer_sync("unknown", [16], [32], [8])
        with self.assertRaises(RuntimeError):
            self.engine.transfer_sync("unknown", 16, 32, 8)
        self.engine.bind_peer("valid", 1, 4)
        with self.assertRaises(ValueError):
            self.engine.bind_peer("valid", 2, 4)
        self.engine.transfer_sync("valid", 16, 32, 8)
        for name, rail in self.rails.items():
            self.assertEqual(
                rail.batch_transfer_sync.call_count, int(name == "ionic_5")
            )

    def test_manager_binds_before_publishing(self):
        from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager

        session = "decode:16003"
        peer = SimpleNamespace(dst_tp_rank=3, dst_attn_tp_size=4, dst_aux_ptrs=[])
        manager = MooncakeKVManager.__new__(MooncakeKVManager)
        manager.engine = self.engine
        manager.session_lock = threading.Lock()
        manager._kv_layout_mismatch = Mock(return_value=None)
        manager._validate_peer_state_layout = Mock(return_value=(True, None))
        manager.check_peer_aux_buffer_count = Mock()
        manager._unblacklist_session = Mock()
        manager.state_layout_rejections = {}
        manager.state_strides_validated = set()
        manager.decode_kv_args_table = {}
        manager._peers = {}
        manager._import_peer = lambda sid, info: self.engine.send_probe(sid)
        self.rails["ionic_7"].send_probe.return_value = 0
        self.assertIsNone(manager._publish_peer_registration(session, peer))
        self.assertEqual(manager._peers[session], 0)
        self.rails["ionic_7"].send_probe.assert_called_once_with(session)


class TestArrayWrites(unittest.TestCase):
    def engine(self, native):
        engine = mc.MooncakeTransferEngine.__new__(mc.MooncakeTransferEngine)
        engine._write_arrays = native
        engine.batch_transfer_sync = Mock(return_value=0)
        return engine

    @staticmethod
    def arrays(count):
        start = np.arange(count, dtype=np.uint64) * 16
        return start, start + 4096, np.full(count, 8, dtype=np.uint64)

    def test_small_batches_and_older_engines_use_lists(self):
        native = Mock(return_value=0)
        for binding, count in ((native, mc._MIN_ARRAY_WRITES - 1), (None, 200)):
            with self.subTest(native=binding is not None, count=count):
                engine, arrays = self.engine(binding), self.arrays(count)
                self.assertEqual(engine.batch_transfer_sync_arrays("peer", *arrays), 0)
                engine.batch_transfer_sync.assert_called_once_with(
                    "peer", *(a.tolist() for a in arrays), None
                )
        native.assert_not_called()

    def test_failed_array_write_is_not_sent_again(self):
        native = Mock(side_effect=[0, -1, RuntimeError("post failed")])
        engine, arrays = self.engine(native), self.arrays(mc._MIN_ARRAY_WRITES)
        results = [engine.batch_transfer_sync_arrays("peer", *arrays) for _ in range(3)]
        self.assertEqual(results, [0, -1, -1])
        self.assertEqual(native.call_args_list, [call("peer", *arrays)] * 3)
        engine.batch_transfer_sync.assert_not_called()


if __name__ == "__main__":
    unittest.main()
