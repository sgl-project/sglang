# SPDX-License-Identifier: Apache-2.0
"""No GPU or RDMA required. The child-process case uses real pipes with fake DMA."""

import os
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, patch

import msgspec
import numpy as np
from sglang.srt.disaggregation.common.head_slice_layout import (
    HeadSliceSegment,
    paged_segment_addresses,
)
from sglang.srt.distributed.device_communicators import pd_send_process as pd
from sglang.srt.distributed.device_communicators import xgmi_transfer_engine as ipc
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _child():
    # Execute the real process loop on CPU without a GPU or network traffic.
    class Fake:
        def __init__(self, host, gpu, devs):
            self.gpu_id = gpu
            self.engine = SimpleNamespace(session_id="test:1")
            self.arrays = True

        def dispatch(self, lane, op, args):
            if op == "write":
                _, src, dst, sizes = args
                assert np.array_equal(
                    np.frombuffer(dst, np.uint64), np.frombuffer(src, np.uint64) + 42
                )
                return int(np.frombuffer(sizes, np.uint64).sum())
            if op == "pages":
                src, dst, lengths = pd._expand(*args[1:], arrays=False)
                return [v.tolist() for v in (src, dst, lengths)]
            if op == "probe":
                if args[0] == "die":
                    os._exit(7)
                return 0
            if op == "bind":
                return None
            raise ValueError(op)

        def close(self):
            pass

    with (
        patch.object(pd, "_Sender", Fake),
        patch.object(pd.torch.cuda, "set_device", lambda gpu: None),
    ):
        pd._child_main()


def _job():
    return {
        "src_base_ptr": 8192,
        "dst_base_ptr": 9000,
        "src_page_bytes": 96,
        "dst_page_bytes": 48,
        "segments": [
            HeadSliceSegment(src_offset=16, dst_offset=0, num_bytes=16),
            HeadSliceSegment(src_offset=80, dst_offset=32, num_bytes=8),
        ],
    }


class TestPDProcess(unittest.TestCase):
    def test_aux_stays_on_tcp_and_state_mappings_are_preserved(self):
        from sglang.srt.disaggregation.mooncake.buffers import BufferKeys
        from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager

        manager = MooncakeKVManager.__new__(MooncakeKVManager)
        manager.kv_args = SimpleNamespace(
            gpu_id=2,
            kv_data_ptrs=[1],
            kv_data_lens=[20],
            aux_data_ptrs=[2],
            aux_data_lens=[32],
            state_data_ptrs=[[3, 4]],
            state_data_lens=[[40, 60]],
        )
        manager._local_keys = BufferKeys.for_buffers([1], [2], [[3, 4]])
        for enabled, expected in [(False, [1, 2, 3, 4]), (True, [1, 3, 4])]:
            manager.engine = SimpleNamespace(supports_process_pages=enabled)
            self.assertEqual(
                [r.ptr for r in manager._kv_args_registrations()], expected
            )

    def test_process_guard_and_single_engine_owner(self):
        from sglang.srt.distributed.device_communicators import (
            mooncake_transfer_engine as mc,
        )

        env = {
            "SGLANG_M31_PD_SEND_PROCESS": "1",
            "SGLANG_M31_PP_MATCHED_RAILS": "1",
            "SGLANG_MOONCAKE_SEND_AUX_TCP": "1",
            "SGLANG_DISAGG_STAGING_BUFFER": "0",
            "SGLANG_HICACHE_MOONCAKE_REUSE_TE": "0",
            "SGLANG_MOONCAKE_TRANSFER_ENGINE": "te",
        }
        with (
            patch.dict(os.environ, env),
            patch.object(mc, "_mooncake_transfer_engine", None),
            patch.object(
                mc,
                "get_disagg",
                return_value=SimpleNamespace(
                    disaggregation_mode="prefill",
                    disaggregation_transfer_backend="mooncake",
                ),
            ),
            patch.object(
                mc, "get_parallel", return_value=SimpleNamespace(pp_size=4, tp_size=1)
            ),
            patch.object(
                mc,
                "get_exec",
                return_value=SimpleNamespace(
                    moe=SimpleNamespace(
                        elastic_ep_backend=None, enable_elastic_expert_backup=False
                    )
                ),
            ),
            patch.object(pd, "ProcessRailTransferEngine") as child,
            patch.object(mc, "MatchedRailTransferEngine") as local,
        ):
            for flag in (
                "SGLANG_M31_PP_MATCHED_RAILS",
                "SGLANG_MOONCAKE_SEND_AUX_TCP",
                "SGLANG_DISAGG_STAGING_BUFFER",
                "SGLANG_HICACHE_MOONCAKE_REUSE_TE",
            ):
                with (
                    patch.dict(os.environ, {flag: str(1 - int(env[flag]))}),
                    self.assertRaises(ValueError),
                ):
                    mc.init_mooncake_transfer_engine("host", 2, "a,b,c,d")
            for _ in range(2):
                self.assertIs(
                    mc.init_mooncake_transfer_engine("host", 2, "a,b,c,d"),
                    child.return_value,
                )
            child.assert_called_once()
            local.assert_not_called()

    def test_export_import_views_and_retire_last(self):
        hip = Mock()

        def allocation(base, size, ptr):
            base._obj.value, size._obj.value = 1000, 512
            return 0

        def open_ipc(address, handle, flags):
            address._obj.value = 5000
            return 0

        hip.hipMemGetAddressRange.side_effect = allocation
        hip.hipIpcGetMemHandle.return_value = 0
        hip.hipIpcOpenMemHandle.side_effect = open_ipc
        hip.hipIpcCloseMemHandle.return_value = 0
        mappings = pd._Mappings(hip)
        with patch.object(ipc, "_hip", return_value=hip):
            regions, handles = pd._export([1008, 1160], [128, 256])
            mappings.register(regions, handles)
            hip.hipIpcGetMemHandle.assert_called_once()
            hip.hipIpcOpenMemHandle.assert_called_once()
            with self.assertRaises(ValueError):
                pd._export([1100], [500])
        addrs = np.array([1008, 1192, 1104], dtype=np.uint64)
        sizes = np.array([8, 4, 32], dtype=np.uint64)
        np.testing.assert_array_equal(mappings.translate(addrs, sizes), addrs + 4000)
        for ptr, size in [(995, 2), (1136, 1), (1104, 33), (1160, 0), (1512, 1)]:
            with self.assertRaises(ValueError):
                mappings.translate(
                    np.array([ptr], np.uint64), np.array([size], np.uint64)
                )
        mappings.deregister([1008])
        hip.hipIpcCloseMemHandle.assert_not_called()
        mappings.deregister([1160])
        hip.hipIpcCloseMemHandle.assert_called_once_with(5000)

    def test_page_parity(self):
        job = _job()
        src = np.array([6, 2, 91], np.int64)
        dst = np.array([13, 2, 3], np.int64)
        expected = paged_segment_addresses(
            **job, src_page_indices=src, dst_page_indices=dst
        )
        for arrays in (True, False):
            decoded = msgspec.msgpack.decode(msgspec.msgpack.encode(job))
            with patch(
                "sglang.srt.disaggregation.common.head_slice_layout.paged_segment_arrays",
                side_effect=paged_segment_addresses,
                create=True,
            ):
                got = pd._expand(decoded, src.tobytes(), dst.tobytes(), arrays)
            self.assertEqual(tuple(v.tolist() for v in got), expected)
            self.assertTrue(
                all(v.dtype == np.uint64 and v.flags.c_contiguous for v in got)
            )
        with self.assertRaises(ValueError):
            pd._expand(job, src.tobytes(), b"", False)

    def test_stage_capacity_and_large_merged_index(self):
        src = [7, 27, 88, 4, 5]
        dst = [55, 32, 190, 11, 42]
        sizes = [3, 28, 4, 50, 8]
        batches = list(pd._batches(*pd._columns((src, dst, sizes)), capacity=16))
        self.assertTrue(all(0 < batch[2].sum() <= 16 for batch in batches))

        def flatten(columns):
            return [
                (int(s) + i, int(d) + i)
                for s, d, length in zip(*columns, strict=True)
                for i in range(int(length))
            ]

        self.assertEqual(
            [x for batch in batches for x in flatten(batch)],
            flatten((src, dst, sizes)),
        )

    def test_child_writes_only_its_own_staging(self):
        s = pd._Sender.__new__(pd._Sender)
        s.staging = Mock()
        s.staging.data_ptr.return_value = 1 << 34
        s.views = Mock()
        s.views.translate.side_effect = lambda src, sizes: src + 6000
        s._gather = Mock()
        s.engine = Mock()
        columns = pd._columns(([50, 64], [2100, 900], [8, 16]))
        for s.arrays in (True, False):
            write = (
                s.engine.write_array_batch if s.arrays else s.engine.batch_transfer_sync
            )
            write.return_value = 0
            self.assertEqual(s.write(4, "peer", columns), 0)
            base = (1 << 34) + 4 * pd._SLOT
            np.testing.assert_array_equal(s._gather.call_args[0][1], [6050, 6064])
            np.testing.assert_array_equal(write.call_args[0][1], [base, base + 8])
            np.testing.assert_array_equal(write.call_args[0][2], [2100, 900])
            np.testing.assert_array_equal(write.call_args[0][3], [8, 16])
            write.return_value = -1
            with self.assertRaisesRegex(RuntimeError, "staging write failed"):
                s.write(4, "peer", columns)

    def test_real_local_process(self):
        cmd = f"import runpy;runpy.run_path({os.path.abspath(__file__)!r})['_child']()"
        with patch.object(pd, "_BOOT", cmd):
            engine = pd.ProcessRailTransferEngine("localhost", 2, "x,y,z,w")
        self.addCleanup(engine.close)
        self.assertTrue(engine.supports_array_writes)
        self.assertEqual(engine.get_session_id(), "test:1")
        self.assertNotEqual(engine._proc.pid, os.getpid())
        engine.bind_peer("session", 0, 4)
        with self.assertRaises(ValueError):
            engine.bind_peer("other", 4, 4)
        with self.assertRaises(ValueError):
            engine.bind_peer("session", 1, 4)

        def send(i):
            return engine.write_array_batch("session", [i], [i + 42], [i + 1])

        with ThreadPoolExecutor(max_workers=16) as pool:
            self.assertEqual(list(pool.map(send, range(100))), list(range(1, 101)))
        src, dst = np.array([29, 4]), np.array([0, 71])
        self.assertEqual(
            engine.write_page_batch("session", _job(), src, dst),
            list(
                paged_segment_addresses(
                    **_job(), src_page_indices=src, dst_page_indices=dst
                )
            ),
        )
        self.assertEqual(engine.send_probe("peer"), 0)
        with self.assertLogs(pd.logger, "ERROR"):
            self.assertEqual(engine.send_probe("die"), -1)
            self.assertEqual(engine.transfer_sync("session", 1, 43, 2), -1)
        self.assertEqual(engine._proc.poll(), 7)

    def test_normal_shutdown(self):
        cmd = f"import runpy;runpy.run_path({os.path.abspath(__file__)!r})['_child']()"
        with patch.object(pd, "_BOOT", cmd):
            engine = pd.ProcessRailTransferEngine("localhost", 2, "x,y,z,w")
        engine.close()
        engine.close()
        self.assertEqual(engine._proc.poll(), 0)

    def test_drain_prevents_deregistration_while_writing(self):
        engine = pd.ProcessRailTransferEngine.__new__(pd.ProcessRailTransferEngine)
        engine._admit = threading.Lock()
        engine._available = pd.queue.SimpleQueue()
        for i in range(pd._LANES):
            engine._available.put(i)
        blocked = threading.Event()
        finished = threading.Event()

        def retire():
            blocked.set()
            with engine._borrow(drain=True):
                finished.set()

        with ThreadPoolExecutor(1) as pool:
            with engine._borrow(drain=False):
                future = pool.submit(retire)
                self.assertTrue(blocked.wait(timeout=2))
                self.assertFalse(finished.is_set())
            future.result(timeout=2)
            self.assertTrue(finished.is_set())


if __name__ == "__main__":
    unittest.main()
