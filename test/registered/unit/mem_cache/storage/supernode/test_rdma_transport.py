"""CPU unit tests for MooncakeRdmaPeerTransport and RDMA read support."""

from __future__ import annotations

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import ctypes
import json
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.distributed.device_communicators.kv_transfer_engine import (
    KVTransferEngine,
    TransferIntent,
)
from sglang.srt.distributed.device_communicators.mooncake_transfer_engine import (
    MooncakeTransferEngine,
)
from sglang.srt.distributed.device_communicators.tent_transfer_engine import (
    TentTransferEngine,
)
from sglang.srt.mem_cache.storage.supernode.rdma_transport import (
    MooncakeRdmaPeerTransport,
)
from sglang.srt.mem_cache.storage.supernode.transport import create_peer_transport
from sglang.srt.mem_cache.unified_cache.linker_config import (
    peer_transport_backend,
    requires_fabric_backend,
)
from sglang.test.test_utils import CustomTestCase


class _FakeRdmaEngine(KVTransferEngine):
    """In-memory KVTransferEngine that validates MR bounds and copies bytes."""

    def __init__(
        self,
        session_id: str,
        *,
        pre_registered: dict[int, int] | None = None,
        peer_engines: dict[str, _FakeRdmaEngine] | None = None,
        fail_read_ret: int = 0,
    ):
        self.session_id = session_id
        self.ib_device = "mlx5_0"
        self.registered: dict[int, int] = dict(pre_registered or {})
        self.peer_engines = peer_engines if peer_engines is not None else {}
        self.fail_read_ret = fail_read_ret
        self.read_calls: list[tuple[str, list[int], list[int], list[int], object]] = []
        self.deregister_calls: list[list[int]] = []

    def _overlaps(self, ptr: int, length: int) -> bool:
        end = ptr + length
        return any(
            ptr < reg_ptr + reg_len and reg_ptr < end
            for reg_ptr, reg_len in self.registered.items()
        )

    def _contains(self, ptr: int, length: int) -> bool:
        end = ptr + length
        return any(
            reg_ptr <= ptr and end <= reg_ptr + reg_len
            for reg_ptr, reg_len in self.registered.items()
        )

    def register(self, ptr: int, length: int) -> None:
        self.registered[ptr] = length

    def deregister(self, ptr: int) -> None:
        self.registered.pop(ptr, None)

    def batch_register(self, ptrs: list[int], lengths: list[int]) -> None:
        for ptr, length in zip(ptrs, lengths, strict=True):
            self.registered[ptr] = length

    def try_register(self, ptr: int, length: int) -> bool:
        if self._overlaps(ptr, length):
            return False
        self.registered[ptr] = length
        return True

    def batch_deregister(self, ptrs: list[int]) -> int:
        self.deregister_calls.append(list(ptrs))
        for ptr in ptrs:
            self.registered.pop(ptr, None)
        return 0

    def batch_transfer_sync(
        self, session_id, buffers, peer_buffer_addresses, lengths, intent=None
    ) -> int:
        return 0

    def batch_transfer_sync_read(
        self, session_id, buffers, peer_buffer_addresses, lengths, intent=None
    ) -> int:
        self.read_calls.append(
            (
                session_id,
                list(buffers),
                list(peer_buffer_addresses),
                list(lengths),
                intent,
            )
        )
        if self.fail_read_ret < 0:
            return self.fail_read_ret
        peer = self.peer_engines[session_id]
        for local_addr, remote_addr, length in zip(
            buffers, peer_buffer_addresses, lengths, strict=True
        ):
            if not self._contains(local_addr, length):
                raise AssertionError(
                    f"Local address {local_addr:#x}+{length} not registered"
                )
            if not peer._contains(remote_addr, length):
                raise AssertionError(
                    f"Remote address {remote_addr:#x}+{length} not registered"
                )
            ctypes.memmove(local_addr, remote_addr, length)
        return 0

    def send_probe(self, peer_session_id: str) -> int:
        return 0


def _make_pool_entry(tensors: list[torch.Tensor], row_span: int):
    meta = []
    for tensor in tensors:
        if tensor.nbytes == 0:
            meta.append((int(tensor.data_ptr()), 0, 0))
        else:
            stride = tensor.stride(0) * tensor.element_size()
            meta.append((int(tensor.data_ptr()), stride, stride * row_span))
    return SimpleNamespace(
        kv_buffer=tensors,
        buffer_meta=[meta],
        _row_span=row_span,
    )


class TestMooncakeRdmaPeerTransport(CustomTestCase):
    def test_config_aliases_and_factory_do_not_require_fabric(self):
        cases = (
            ("mooncake_rdma", {}),
            ("rdma", {}),
            ({"backend": " RDMA "}, {}),
            (
                {
                    "backend": "mooncake_rdma",
                    "ib_device": "mlx5_0",
                    "max_batch_size": 8,
                },
                {"ib_device": "mlx5_0", "max_batch_size": 8},
            ),
            (
                {
                    "backend": "rdma",
                    "hostname": "10.0.0.2",
                    "config": {"max_batch_size": 16, "intent": "background"},
                },
                {
                    "hostname": "10.0.0.2",
                    "max_batch_size": 16,
                    "intent": "background",
                },
            ),
        )
        for spec, expected_cfg in cases:
            peer_cfg = {"transport": spec}
            memory = SimpleNamespace(
                enable_unified_cache_external_linker=True,
                unified_cache_external_linker_backend="supernode",
                unified_cache_external_linker_config={"peer": peer_cfg},
            )
            with (
                self.subTest(spec=spec),
                patch(
                    "sglang.srt.mem_cache.storage.supernode.rdma_transport."
                    "MooncakeRdmaPeerTransport"
                ) as cls,
            ):
                self.assertEqual(peer_transport_backend(peer_cfg), "mooncake_rdma")
                self.assertFalse(requires_fabric_backend(memory))
                create_peer_transport(2, peer_cfg)
                cls.assert_called_once_with(2, expected_cfg)

        # String backend with top-level transport_config
        peer_cfg = {
            "transport": "rdma",
            "transport_config": {"max_batch_size": 64},
        }
        with patch(
            "sglang.srt.mem_cache.storage.supernode.rdma_transport."
            "MooncakeRdmaPeerTransport"
        ) as cls:
            create_peer_transport(1, peer_cfg)
            cls.assert_called_once_with(1, {"max_batch_size": 64})

    def test_config_validation(self):
        engine = _FakeRdmaEngine("10.0.0.1:15000")
        with self.assertRaisesRegex(ValueError, "Unknown"):
            MooncakeRdmaPeerTransport(0, {"bad_key": 1}, transfer_engine=engine)
        with self.assertRaisesRegex(ValueError, "max_batch_size"):
            MooncakeRdmaPeerTransport(0, {"max_batch_size": 0}, transfer_engine=engine)
        with self.assertRaisesRegex(ValueError, "max_batch_size"):
            MooncakeRdmaPeerTransport(
                0, {"max_batch_size": True}, transfer_engine=engine
            )
        with self.assertRaisesRegex(ValueError, "max_batch_bytes"):
            MooncakeRdmaPeerTransport(0, {"max_batch_bytes": 0}, transfer_engine=engine)
        with self.assertRaisesRegex(ValueError, "max_batch_bytes"):
            MooncakeRdmaPeerTransport(
                0, {"max_batch_bytes": True}, transfer_engine=engine
            )
        with self.assertRaisesRegex(ValueError, "intent"):
            MooncakeRdmaPeerTransport(0, {"intent": "urgent"}, transfer_engine=engine)
        with self.assertRaisesRegex(ValueError, "standalone"):
            MooncakeRdmaPeerTransport(0, {"standalone": "yes"}, transfer_engine=engine)
        with self.assertRaisesRegex(ValueError, "hostname"):
            MooncakeRdmaPeerTransport(0, {"hostname": ""}, transfer_engine=engine)

    def test_validate_endpoints(self):
        transport = MooncakeRdmaPeerTransport(
            0, transfer_engine=_FakeRdmaEngine("10.0.0.1:15000")
        )
        transport.validate_endpoints(("10.0.0.1:29500", "10.0.0.2:29500"))
        transport.validate_endpoints(("/tmp/peer0.sock", "/tmp/peer1.sock"))
        with self.assertRaisesRegex(ValueError, "non-empty"):
            transport.validate_endpoints(("10.0.0.1:29500", ""))
        with self.assertRaisesRegex(ValueError, "host:port"):
            transport.validate_endpoints(("node-without-port",))

    def test_export_registration_overlap_and_teardown(self):
        shared_buf = torch.arange(32, dtype=torch.int32).view(8, 4)
        owned_buf = torch.arange(32, dtype=torch.int32).view(8, 4)
        empty_buf = torch.empty(0, dtype=torch.int32)

        engine = _FakeRdmaEngine(
            "10.0.0.1:15000",
            pre_registered={int(shared_buf.data_ptr()): int(shared_buf.nbytes)},
        )
        transport = MooncakeRdmaPeerTransport(0, transfer_engine=engine)

        # Non-contiguous tensor rejected.
        with self.assertRaisesRegex(ValueError, "contiguous"):
            transport.export(owned_buf.t())

        # Shared PD region is exported without claiming ownership; owned region is claimed.
        shared_desc = transport.export(shared_buf)
        owned_desc = transport.export(owned_buf)
        empty_desc = transport.export(empty_buf)
        # Re-exporting returns cached descriptor without re-registering.
        self.assertEqual(transport.export(owned_buf), owned_desc)

        # Descriptors survive JSON roundtrip as used by ControlService RPCs.
        self.assertEqual(
            json.loads(json.dumps(shared_desc)),
            ["10.0.0.1:15000", int(shared_buf.data_ptr()), int(shared_buf.nbytes)],
        )
        self.assertEqual(empty_desc, ("10.0.0.1:15000", int(empty_buf.data_ptr()), 0))
        self.assertEqual(
            transport._owned_registrations,
            {(int(owned_buf.data_ptr()), int(owned_buf.nbytes))},
        )

        # close() (called on peer restart) keeps local exports registered.
        transport.close()
        self.assertIn(int(owned_buf.data_ptr()), engine.registered)
        self.assertIn(int(shared_buf.data_ptr()), engine.registered)

        # deregister_exports() releases only owned regions, preserving shared PD buffers.
        transport.deregister_exports()
        self.assertNotIn(int(owned_buf.data_ptr()), engine.registered)
        self.assertIn(int(shared_buf.data_ptr()), engine.registered)
        self.assertEqual(engine.deregister_calls, [[int(owned_buf.data_ptr())]])

    def test_copy_coalesces_runs_chunks_batches_and_copies_bytes(self):
        peers: dict[str, _FakeRdmaEngine] = {}
        src_engine = _FakeRdmaEngine("10.0.0.1:15000", peer_engines=peers)
        dst_engine = _FakeRdmaEngine("10.0.0.2:15000", peer_engines=peers)
        peers[src_engine.session_id] = src_engine
        peers[dst_engine.session_id] = dst_engine

        src_transport = MooncakeRdmaPeerTransport(0, transfer_engine=src_engine)
        dst_transport = MooncakeRdmaPeerTransport(
            0,
            {"max_batch_size": 3, "intent": "background"},
            transfer_engine=dst_engine,
        )

        # 2 layers + 1 elided 0-byte layer; row_span=2 (page_size=2).
        src_tensors = [
            torch.arange(1, 49, dtype=torch.int32).view(12, 4),
            torch.arange(101, 149, dtype=torch.int32).view(12, 4),
            torch.empty(0, dtype=torch.int32),
        ]
        dst_tensors = [
            torch.zeros(12, 4, dtype=torch.int32),
            torch.zeros(12, 4, dtype=torch.int32),
            torch.empty(0, dtype=torch.int32),
        ]

        # Simulate JSON RPC transport of exported peer descriptors.
        exported = json.loads(
            json.dumps([src_transport.export(t) for t in src_tensors])
        )
        for t in dst_tensors:
            dst_transport.export(t)
        dst_entry = _make_pool_entry(dst_tensors, row_span=2)

        # Runs: (0->6, count=2 pages=4 rows) and (8->2, count=1 page=2 rows)
        # Across 2 non-empty layers => 4 slices total; max_batch_size=3 => 2 calls (3 + 1).
        source_rows = [0, 2, 8]
        target_rows = [6, 8, 2]
        stream = MagicMock()

        copied = dst_transport.copy(
            source_rows, target_rows, dst_entry, exported, stream
        )

        expected_bytes = 2 * (6 * 4 * 4)  # 2 layers * 6 rows * 4 int32 * 4 bytes
        self.assertEqual(copied, expected_bytes)
        stream.synchronize.assert_called_once()
        self.assertEqual(len(dst_engine.read_calls), 2)
        self.assertEqual(len(dst_engine.read_calls[0][1]), 3)
        self.assertEqual(len(dst_engine.read_calls[1][1]), 1)
        self.assertEqual(dst_engine.read_calls[0][0], "10.0.0.1:15000")
        self.assertEqual(dst_engine.read_calls[0][4], TransferIntent.BACKGROUND)

        # Verify byte-exact copy on copied rows and untouched zeros elsewhere.
        for src, dst in zip(src_tensors[:2], dst_tensors[:2], strict=True):
            self.assertTrue(torch.equal(dst[6:10], src[0:4]))
            self.assertTrue(torch.equal(dst[2:4], src[8:10]))
            self.assertTrue(torch.equal(dst[0:2], torch.zeros(2, 4, dtype=torch.int32)))
            self.assertTrue(torch.equal(dst[4:6], torch.zeros(2, 4, dtype=torch.int32)))
            self.assertTrue(
                torch.equal(dst[10:12], torch.zeros(2, 4, dtype=torch.int32))
            )

        # Simulate peer restart calling close(), then verify subsequent pull still works.
        dst_transport.close()
        copied_after_restart = dst_transport.copy([4], [0], dst_entry, exported, stream)
        self.assertEqual(copied_after_restart, 2 * (2 * 4 * 4))
        for src, dst in zip(src_tensors[:2], dst_tensors[:2], strict=True):
            self.assertTrue(torch.equal(dst[0:2], src[4:6]))

    def test_copy_chunks_batches_and_splits_slices_by_max_batch_bytes(self):
        peers: dict[str, _FakeRdmaEngine] = {}
        src_engine = _FakeRdmaEngine("10.0.0.1:15000", peer_engines=peers)
        dst_engine = _FakeRdmaEngine("10.0.0.2:15000", peer_engines=peers)
        peers[src_engine.session_id] = src_engine
        peers[dst_engine.session_id] = dst_engine

        src_transport = MooncakeRdmaPeerTransport(0, transfer_engine=src_engine)
        # Each 2-row page is 2 * 4 * 4 = 32 bytes; 4 contiguous rows = 64 bytes.
        # max_batch_bytes=48 splits each 64-byte layer slice into (48, 16) and
        # enforces every batch_transfer_sync_read call stays <= 48 bytes.
        dst_transport = MooncakeRdmaPeerTransport(
            0,
            {"max_batch_size": 100, "max_batch_bytes": 48},
            transfer_engine=dst_engine,
        )

        src_tensors = [
            torch.arange(1, 33, dtype=torch.int32).view(8, 4),
            torch.arange(101, 133, dtype=torch.int32).view(8, 4),
        ]
        dst_tensors = [
            torch.zeros(8, 4, dtype=torch.int32),
            torch.zeros(8, 4, dtype=torch.int32),
        ]
        exported = [src_transport.export(t) for t in src_tensors]
        for t in dst_tensors:
            dst_transport.export(t)
        dst_entry = _make_pool_entry(dst_tensors, row_span=2)

        copied = dst_transport.copy([0, 2], [4, 6], dst_entry, exported, None)
        self.assertEqual(copied, 128)
        # Sub-slices: [48, 16, 48, 16] => 4 batches, each <= 48 bytes.
        self.assertEqual(len(dst_engine.read_calls), 4)
        for _, _, _, lengths, _ in dst_engine.read_calls:
            self.assertLessEqual(sum(lengths), 48)
        for src, dst in zip(src_tensors, dst_tensors, strict=True):
            self.assertTrue(torch.equal(dst[4:8], src[0:4]))
            self.assertTrue(torch.equal(dst[0:4], torch.zeros(4, 4, dtype=torch.int32)))

    def test_copy_validation_and_error_propagation(self):
        peers: dict[str, _FakeRdmaEngine] = {}
        src_engine = _FakeRdmaEngine("10.0.0.1:15000", peer_engines=peers)
        dst_engine = _FakeRdmaEngine(
            "10.0.0.2:15000", peer_engines=peers, fail_read_ret=-1
        )
        peers[src_engine.session_id] = src_engine
        peers[dst_engine.session_id] = dst_engine

        src_transport = MooncakeRdmaPeerTransport(0, transfer_engine=src_engine)
        dst_transport = MooncakeRdmaPeerTransport(0, transfer_engine=dst_engine)

        src_buf = torch.zeros(8, 4, dtype=torch.int32)
        dst_buf = torch.zeros(8, 4, dtype=torch.int32)
        desc = src_transport.export(src_buf)
        dst_transport.export(dst_buf)
        entry = _make_pool_entry([dst_buf], row_span=2)

        # Empty rows is a fast no-op.
        self.assertEqual(dst_transport.copy([], [], entry, [desc], None), 0)
        self.assertEqual(dst_engine.read_calls, [])

        with self.assertRaisesRegex(ValueError, "row count"):
            dst_transport.copy([0, 2], [0], entry, [desc], None)
        with self.assertRaisesRegex(ValueError, "buffer count"):
            dst_transport.copy([0], [0], entry, [desc, desc], None)
        with self.assertRaisesRegex(ValueError, "descriptor"):
            dst_transport.copy([0], [0], entry, [("only-two", 123)], None)
        with self.assertRaisesRegex(ValueError, "range or row layout"):
            dst_transport.copy([8], [0], entry, [desc], None)
        with self.assertRaisesRegex(ValueError, "range or row layout"):
            dst_transport.copy([-2], [0], entry, [desc], None)

        # Mixed peer sessions rejected.
        entry2 = _make_pool_entry([dst_buf, dst_buf], row_span=2)
        other_desc = ("10.0.0.9:15000", desc[1], desc[2])
        with self.assertRaisesRegex(ValueError, "multiple RDMA sessions"):
            dst_transport.copy([0], [0], entry2, [desc, other_desc], None)

        # RDMA engine failure raises RuntimeError.
        with self.assertRaisesRegex(RuntimeError, "Mooncake RDMA batch read"):
            dst_transport.copy([0], [0], entry, [desc], None)

    def test_engine_resolution_reuses_shared_or_inits_standalone(self):
        shared = _FakeRdmaEngine("10.0.0.1:15000")
        with patch(
            "sglang.srt.distributed.device_communicators.mooncake_transfer_engine."
            "get_mooncake_transfer_engine",
            return_value=shared,
        ):
            t = MooncakeRdmaPeerTransport(0)
            self.assertIs(t.engine, shared)

        created = _FakeRdmaEngine("10.0.0.2:15001")
        with (
            patch(
                "sglang.srt.distributed.device_communicators.mooncake_transfer_engine."
                "get_mooncake_transfer_engine",
                return_value=None,
            ),
            patch(
                "sglang.srt.distributed.device_communicators.mooncake_transfer_engine."
                "init_mooncake_transfer_engine",
                return_value=created,
            ) as init_fn,
        ):
            t = MooncakeRdmaPeerTransport(
                3, {"hostname": "10.0.0.2", "ib_device": "mlx5_2"}
            )
            self.assertIs(t.engine, created)
            init_fn.assert_called_once_with(
                hostname="10.0.0.2", gpu_id=3, ib_device="mlx5_2"
            )

        dedicated = _FakeRdmaEngine("10.0.0.3:15002")
        with patch(
            "sglang.srt.distributed.device_communicators.mooncake_transfer_engine."
            "MooncakeTransferEngine",
            return_value=dedicated,
        ) as te_cls:
            t = MooncakeRdmaPeerTransport(
                1,
                {
                    "standalone": True,
                    "hostname": "10.0.0.3",
                    "ib_device": "mlx5_1",
                },
            )
            self.assertIs(t.engine, dedicated)
            te_cls.assert_called_once_with(
                hostname="10.0.0.3", gpu_id=1, ib_device="mlx5_1"
            )

        dedicated_tent = _FakeRdmaEngine("10.0.0.4:15003")
        from sglang.srt.environ import envs

        with (
            envs.SGLANG_MOONCAKE_TRANSFER_ENGINE.override("tent"),
            patch(
                "sglang.srt.distributed.device_communicators.tent_transfer_engine."
                "TentTransferEngine",
                return_value=dedicated_tent,
            ) as tent_cls,
        ):
            t = MooncakeRdmaPeerTransport(
                1,
                {
                    "standalone": True,
                    "hostname": "10.0.0.4",
                    "ib_device": '{"1": "mlx5_3"}',
                },
            )
            self.assertIs(t.engine, dedicated_tent)
            tent_cls.assert_called_once_with(
                hostname="10.0.0.4", ib_device="mlx5_3", gpu_id=1
            )


class TestTransferEngineReadMethods(CustomTestCase):
    def test_mooncake_transfer_engine_batch_read_native_and_fallback(self):
        class _NativeBinding:
            def __init__(self):
                self.batch_read_calls = []

            def initialize(self, hostname, metadata, protocol, device):
                return 0

            def get_rpc_port(self):
                return 15100

            def batch_transfer_sync_read(self, sid, locals_, remotes, lengths):
                self.batch_read_calls.append((sid, locals_, remotes, lengths))
                return 0

        class _LegacyBinding:
            def __init__(self):
                self.read_calls = []

            def initialize(self, hostname, metadata, protocol, device):
                return 0

            def get_rpc_port(self):
                return 15101

            def transfer_sync_read(self, sid, local, remote, length):
                self.read_calls.append((sid, local, remote, length))
                return 0

        fake_pkg = ModuleType("mooncake")
        fake_mod = ModuleType("mooncake.engine")
        fake_mod.TransferEngine = _NativeBinding
        with patch.dict(
            sys.modules, {"mooncake": fake_pkg, "mooncake.engine": fake_mod}
        ):
            te = MooncakeTransferEngine(hostname="127.0.0.1", gpu_id=0)

        self.assertEqual(te.get_session_id(), "127.0.0.1:15100")
        self.assertEqual(te.batch_transfer_sync_read("s:1", [], [], []), 0)
        self.assertEqual(te.engine.batch_read_calls, [])

        ret = te.batch_transfer_sync_read("s:1", [10, 20], [30, 40], [8, 16])
        self.assertEqual(ret, 0)
        self.assertEqual(
            te.engine.batch_read_calls, [("s:1", [10, 20], [30, 40], [8, 16])]
        )

        # Fallback path when underlying mooncake binding lacks batch_transfer_sync_read.
        fake_mod.TransferEngine = _LegacyBinding
        with patch.dict(
            sys.modules, {"mooncake": fake_pkg, "mooncake.engine": fake_mod}
        ):
            legacy_te = MooncakeTransferEngine(hostname="127.0.0.1", gpu_id=0)
        self.assertEqual(
            legacy_te.batch_transfer_sync_read("s:1", [10, 20], [30, 40], [8, 16]), 0
        )
        self.assertEqual(
            legacy_te.engine.read_calls, [("s:1", 10, 30, 8), ("s:1", 20, 40, 16)]
        )

    def test_mooncake_batch_register_mixed_overlap_registers_remaining_regions(self):
        class _OverlapBinding:
            def __init__(self):
                self.registered: dict[int, int] = {}
                self.fail_ptr: int | None = None

            def initialize(self, hostname, metadata, protocol, device):
                return 0

            def get_rpc_port(self):
                return 15102

            def batch_register_memory(self, ptrs, lengths):
                for ptr, length in zip(ptrs, lengths):
                    if ptr == self.fail_ptr:
                        return -1
                    end = ptr + length
                    if any(
                        ptr < r_ptr + r_len and r_ptr < end
                        for r_ptr, r_len in self.registered.items()
                    ):
                        return -7  # ERR_ADDRESS_OVERLAPPED
                for ptr, length in zip(ptrs, lengths):
                    self.registered[ptr] = length
                return 0

        fake_pkg = ModuleType("mooncake")
        fake_mod = ModuleType("mooncake.engine")
        fake_mod.TransferEngine = _OverlapBinding
        with patch.dict(
            sys.modules, {"mooncake": fake_pkg, "mooncake.engine": fake_mod}
        ):
            te = MooncakeTransferEngine(hostname="127.0.0.1", gpu_id=0)

        # Simulate SupernodeLinker registering KV buffer before PD registers KV + aux.
        self.assertTrue(te.try_register(1000, 256))
        te.batch_register([1000, 4000], [256, 128])
        self.assertEqual(te.engine.registered, {1000: 256, 4000: 128})
        te.batch_register([], [])

        # Real non-overlap errors during fallback still raise RuntimeError.
        te.engine.fail_ptr = 8000
        with self.assertRaisesRegex(RuntimeError, "Mooncake failed to register"):
            te.batch_register([1000, 8000], [256, 64])

    def test_tent_transfer_engine_batch_read_uses_read_opcode_and_try_register_overlap(
        self,
    ):
        submitted: list[tuple[int, list[tuple]]] = []
        registered_batches: list[tuple[list[int], list[int]]] = []

        class _FakeTentBinding:
            def __init__(self, config_path):
                self.config_path = config_path

            def available(self):
                return True

            def get_rpc_server_port(self):
                return 16100

            def register_local_memory_batch(self, ptrs, lengths):
                registered_batches.append((ptrs, lengths))

            def open_segment(self, session_id):
                return 7

            def close_segment(self, handle):
                pass

            def allocate_transfer_batch(self, count):
                return 99

            def submit_transfer(self, batch_id, requests):
                submitted.append((batch_id, requests))

            def get_transfer_status_overall(self, batch_id):
                return SimpleNamespace(state="COMPLETED")

            def free_transfer_batch(self, batch_id):
                pass

        fake_tent = SimpleNamespace(
            PRIO_HIGH=1,
            PRIO_LOW=2,
            TransportType=SimpleNamespace(UNSPEC=0),
            IntentType=SimpleNamespace(FOREGROUND_GET=10, BACKGROUND_PREFETCH=20),
            TransferStatusEnum=SimpleNamespace(
                COMPLETED="COMPLETED",
                FAILED="FAILED",
                TIMEOUT="TIMEOUT",
                CANCELED="CANCELED",
                INVALID="INVALID",
            ),
            OpCode=SimpleNamespace(WRITE="WRITE_OP", READ="READ_OP"),
            TentException=RuntimeError,
            InternalError=RuntimeError,
            Request=lambda *args: args,
            TransferEngine=_FakeTentBinding,
        )

        with patch(
            "sglang.srt.distributed.device_communicators.tent_transfer_engine._import_tent",
            return_value=fake_tent,
        ):
            tent_eng = TentTransferEngine(
                hostname="127.0.0.1", ib_device=None, gpu_id=0
            )
        self.addCleanup(tent_eng._submit_pool.shutdown)

        self.assertTrue(tent_eng.try_register(1000, 256))
        # Overlapping range returns False without re-registering.
        self.assertFalse(tent_eng.try_register(1100, 64))
        # Disjoint range delegates to register_local_memory_batch.
        self.assertTrue(tent_eng.try_register(2000, 128))
        # Mixed batch_register skips already-registered regions and registers new ones.
        tent_eng.batch_register([1000, 3000], [256, 64])
        tent_eng.batch_register([1000], [256])
        self.assertEqual(
            registered_batches,
            [([1000], [256]), ([2000], [128]), ([3000], [64])],
        )

        # batch_transfer_sync_read submits TENT requests with OpCode.READ.
        rc = tent_eng.batch_transfer_sync_read(
            "peer:1", [10], [20], [32], intent=TransferIntent.FOREGROUND
        )
        self.assertEqual(rc, 0)
        self.assertEqual(len(submitted), 1)
        batch_id, requests = submitted[0]
        self.assertEqual(batch_id, 99)
        self.assertEqual(requests[0][:5], ("READ_OP", 10, 7, 20, 32))


if __name__ == "__main__":
    unittest.main()
