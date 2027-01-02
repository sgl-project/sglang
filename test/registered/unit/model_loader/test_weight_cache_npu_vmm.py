# SPDX-License-Identifier: Apache-2.0
import ctypes
import gc
import socket
import sys
import unittest
import weakref
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.platforms.npu import NPUDeviceMixin
from sglang.srt.weight_cache import npu_vmm, transport
from sglang.srt.weight_cache.npu_vmm import (
    NpuVmmDriver,
    NpuVmmTransportBackend,
    _AclMemLocation,
    _AclPhysicalMemProp,
)
from sglang.srt.weight_cache.protocol import recv_msg
from sglang.srt.weight_cache.transport import WeightCacheTransportBackend
from sglang.srt.weight_cache.vmm_layout import SLOT_ALIGNMENT
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=3, suite="extra-a-test-npu")


class _FakeAclLib:
    """Minimal mock for libascendcl.so VMM APIs enforcing CANN 9.2.0 semantics."""

    def __init__(self, *, map_failures=()):
        self.events = []
        self.map_failures = list(map_failures)
        self.exported_handles = set()
        self.whitelisted_pids = {}
        self.mapped_ptrs = set()
        self.freed_handles = []
        self._next_handle = 100
        self._next_va = 0x10000000
        self._next_shareable = 3000000000

    def aclrtMemGetAllocationGranularity(self, prop_ptr, option, gran_ptr):
        gran_ptr._obj.value = 2 << 20
        return 0

    def aclrtMallocPhysical(self, handle_ptr, size, prop_ptr, flags):
        self._next_handle += 1
        handle_ptr._obj.value = self._next_handle
        return 0

    def aclrtFreePhysical(self, handle):
        handle_val = (
            handle.value if isinstance(handle, ctypes.c_void_p) else int(handle)
        )
        self.events.append(("free_physical", handle_val))
        self.freed_handles.append(handle_val)
        return 0

    def aclrtReserveMemAddress(self, vir_ptr, size, alignment, expect_ptr, flags):
        addr = self._next_va
        self._next_va += size
        vir_ptr._obj.value = addr
        self.events.append(("reserve", addr, size))
        return 0

    def aclrtReleaseMemAddress(self, vir_ptr):
        addr = vir_ptr.value if isinstance(vir_ptr, ctypes.c_void_p) else int(vir_ptr)
        self.events.append(("release_va", addr))
        return 0

    def aclrtMapMem(self, vir_ptr, size, offset, handle, flags):
        ptr = vir_ptr.value if isinstance(vir_ptr, ctypes.c_void_p) else int(vir_ptr)
        handle_val = (
            handle.value if isinstance(handle, ctypes.c_void_p) else int(handle)
        )
        if self.map_failures:
            rc = self.map_failures.pop(0)
            if rc != 0:
                return rc
        self.mapped_ptrs.add(ptr)
        self.events.append(("map", ptr, handle_val))
        return 0

    def aclrtUnmapMem(self, vir_ptr):
        ptr = vir_ptr.value if isinstance(vir_ptr, ctypes.c_void_p) else int(vir_ptr)
        self.mapped_ptrs.discard(ptr)
        self.events.append(("unmap", ptr))
        return 0

    def aclrtMemExportToShareableHandle(self, handle, handle_type, flags, sh_ptr):
        handle_val = (
            handle.value if isinstance(handle, ctypes.c_void_p) else int(handle)
        )
        # CANN allows exporting a physical handle at most once.
        if handle_val in self.exported_handles:
            return 507899
        self.exported_handles.add(handle_val)
        self._next_shareable += 1
        sh = self._next_shareable
        sh_ptr._obj.value = sh
        self.whitelisted_pids.setdefault(sh, set())
        return 0

    def aclrtMemSetPidToShareableHandle(self, sh, pid_arr, pid_num):
        pids = [int(pid_arr[i]) for i in range(pid_num)]
        self.whitelisted_pids.setdefault(int(sh), set()).update(pids)
        self.events.append(("set_pid", int(sh), pids))
        return 0

    def aclrtMemImportFromShareableHandle(self, sh, device_id, handle_ptr):
        self._next_handle += 1
        handle_ptr._obj.value = self._next_handle
        self.events.append(("import", int(sh), self._next_handle))
        return 0

    def aclrtDeviceGetBareTgid(self, tgid_ptr):
        tgid_ptr._obj.value = 424242
        return 0


class NpuVmmDriverTest(unittest.TestCase):
    def test_npu_device_uuid_disambiguates_with_phy_id(self):
        fake_npu = SimpleNamespace(
            get_device_properties=mock.MagicMock(
                return_value=SimpleNamespace(uuid="uuid-0")
            )
        )
        with (
            mock.patch.object(torch, "npu", fake_npu, create=True),
            mock.patch(
                "sglang.srt.platforms.npu._get_npu_phy_id", side_effect=[None, 2]
            ),
        ):
            self.assertEqual(NPUDeviceMixin().get_device_uuid(0), "uuid-0")
            self.assertEqual(NPUDeviceMixin().get_device_uuid(0), "uuid-0-phy2")

    def test_physical_mem_prop_layout(self):
        self.assertEqual(ctypes.sizeof(_AclPhysicalMemProp), 32)
        self.assertEqual([name for name, _ in _AclMemLocation._fields_], ["id", "type"])
        loc = _AclMemLocation(3, 1)
        self.assertEqual(loc.id, 3)
        self.assertEqual(loc.type, 1)

    def test_create_and_get_vmm_transport_backend(self):
        lib = _FakeAclLib()
        with (
            mock.patch.object(npu_vmm, "_acl", return_value=lib),
            mock.patch.object(
                npu_vmm, "_npu_device", side_effect=lambda dev_id: torch.device("cpu")
            ),
            mock.patch.object(transport, "is_npu", return_value=True),
        ):
            backend = transport.create_daemon_transport_backend("vmm_fd", 2)
            client = transport.get_client_transport_backend("vmm_fd")
        self.assertIsInstance(backend, NpuVmmTransportBackend)
        self.assertIsInstance(backend, WeightCacheTransportBackend)
        self.assertIsInstance(client, NpuVmmTransportBackend)
        self.assertEqual(backend.name, "vmm_fd")
        self.assertEqual(backend.exported_bytes, 0)
        self.assertEqual(backend.num_allocations, 0)
        self.assertEqual(backend._granularity, 2 << 20)
        self.assertEqual(len(lib.exported_handles), 1)
        self.assertEqual(len(lib.freed_handles), 1)

    def test_prepare_export_preserves_formats_and_drops_sources(self):
        gran = 2 << 20
        expiring = []
        releases = []

        class _Reservation:
            base = 0x10000000

            def __init__(self):
                self.closed = False

            def map(self, offset, size):
                return ("handle", offset, size)

            def close(self):
                self.closed = True

        driver = mock.Mock(spec=NpuVmmDriver)
        driver.reserve.side_effect = lambda size, prop: _Reservation()
        driver.export_shareable_handle.side_effect = lambda handle: len(releases) + 1
        driver.prepare_allocation.side_effect = lambda device, size, slots: (
            releases.append((size, [slot.offset for slot in slots])),
            gc.collect(),
            expiring.append(all(ref() is None for ref in weakrefs)),
        )

        state_tensors = {}
        nz = torch.randn(4, 4)
        nd = torch.randn(8)
        weakrefs = [weakref.ref(nz), weakref.ref(nd)]
        state_tensors["nz"] = (nz, True)
        state_tensors["nd"] = (nd, False)
        del nz, nd

        fake_npu = SimpleNamespace(
            empty_cache=lambda: None,
            mem_get_info=lambda device: (1 << 40, 1 << 40),
            synchronize=lambda device: None,
        )
        fake_torch_npu = SimpleNamespace(
            get_npu_format=lambda tensor: 29 if tensor.ndim == 2 else 2
        )
        with (
            mock.patch.object(npu_vmm, "_acl", return_value=object()),
            mock.patch.object(torch, "npu", fake_npu, create=True),
            mock.patch.dict(sys.modules, {"torch_npu": fake_torch_npu}),
            mock.patch.object(
                npu_vmm,
                "_npu_tensor_from_pointer",
                side_effect=lambda pointer, nbytes, *, device: torch.empty(
                    nbytes, dtype=torch.uint8
                ),
            ),
            mock.patch.object(npu_vmm, "_pack_npu_slot"),
        ):
            backend = NpuVmmTransportBackend(
                device=torch.device("cpu"), prop=object(), granularity=gran
            )
            backend._driver = driver
            entries = backend.prepare_export(state_tensors)
            self.assertEqual(backend.exported_bytes, gran)
            self.assertEqual(backend.num_allocations, 1)
            backend.close()

        self.assertEqual(entries["nz"]["npu_format"], 29)
        self.assertNotIn("npu_format", entries["nd"])
        self.assertEqual(expiring, [True])
        self.assertEqual(releases, [(gran, [0, SLOT_ALIGNMENT])])

    def test_map_failure_rolls_back_unmap_before_free_and_releases_unmapped(self):
        lib = _FakeAclLib(map_failures=[0, 507899])
        with (
            mock.patch.object(npu_vmm, "_acl", return_value=lib),
            mock.patch.object(npu_vmm, "_current_npu_device", return_value=0),
            mock.patch.object(
                npu_vmm, "_npu_device", side_effect=lambda dev_id: torch.device("cpu")
            ),
        ):
            client = NpuVmmTransportBackend()
            gran = 2 << 20
            with self.assertRaisesRegex(RuntimeError, "aclrtMapMem"):
                client._map_imported([3001, 3002], [gran, gran])

        # Verify unmap ran before freeing mapped handle[0], and unmapped handle[1]
        # was also released, followed by release_va.
        unmap_idx = next(i for i, e in enumerate(lib.events) if e[0] == "unmap")
        free_indices = [i for i, e in enumerate(lib.events) if e[0] == "free_physical"]
        self.assertEqual(len(free_indices), 2)
        self.assertLess(unmap_idx, free_indices[0])
        release_va_idx = next(
            i for i, e in enumerate(lib.events) if e[0] == "release_va"
        )
        self.assertLess(free_indices[0], release_va_idx)

    def test_socketpair_exchange_sequential_clients_and_close_order(self):
        lib = _FakeAclLib()
        with (
            mock.patch.object(npu_vmm, "_acl", return_value=lib),
            mock.patch.object(npu_vmm, "_current_npu_device", return_value=0),
            mock.patch.object(
                npu_vmm, "_npu_device", side_effect=lambda dev_id: torch.device("cpu")
            ),
        ):
            driver = NpuVmmDriver()
            prop = driver.prop(0)
            gran = driver.granularity(prop)
            exporter = NpuVmmTransportBackend()
            res = driver.reserve(2 * gran, prop)
            h0 = res.map(0, gran)
            h1 = res.map(gran, gran)
            exporter._reservation = res
            exporter._shareable_handles = [
                driver.export_shareable_handle(h0),
                driver.export_shareable_handle(h1),
            ]
            exporter._alloc_sizes = [gran, gran]

            # Missing client_tgid must fail fast when shareable handles are non-empty.
            s1, s2 = socket.socketpair()
            with s1, s2:
                with self.assertRaisesRegex(RuntimeError, "client_tgid"):
                    exporter.send_fetch_state_response(
                        s1, config={}, entries={}, pid=1, client_tgid=None
                    )

            # Two sequential clients reuse the same exported shareable handles
            # with per-client PID whitelisting and no POSIX fd transfer.
            for tgid in (11111, 22222):
                client = NpuVmmTransportBackend()
                sender, receiver = socket.socketpair()
                with sender, receiver:
                    try:
                        exporter.send_fetch_state_response(
                            sender,
                            config={},
                            entries={},
                            pid=1,
                            client_tgid=tgid,
                        )
                        msg = recv_msg(receiver)
                        self.assertEqual(
                            msg["shareable_handles"], exporter._shareable_handles
                        )
                        client.recv_fetch_state_response(receiver, msg)
                        self.assertEqual(client.num_allocations, 2)
                    finally:
                        client.close()

                # Both handles were unmapped before being freed on close.
                unmaps = [i for i, e in enumerate(lib.events) if e[0] == "unmap"]
                frees = [i for i, e in enumerate(lib.events) if e[0] == "free_physical"]
                self.assertEqual(len(unmaps), 2)
                self.assertEqual(len(frees), 2)
                self.assertLess(max(unmaps), min(frees))
                lib.events.clear()

            for sh in exporter._shareable_handles:
                self.assertEqual(lib.whitelisted_pids[sh], {11111, 22222})
            exporter.close()


if __name__ == "__main__":
    unittest.main()
