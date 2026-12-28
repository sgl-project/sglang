"""VMM packing, aliasing, allocation lifetimes and FD passing with host memory."""

import array
import contextlib
import copy
import os
import socket
import unittest
import weakref
from types import SimpleNamespace
from unittest import mock

import torch
from torch.multiprocessing.reductions import StorageWeakRef

from sglang.srt.utils import cuda_vmm_utils
from sglang.srt.weight_cache import transport
from sglang.srt.weight_cache.schema import SnapshotManifest, StorageMeta
from sglang.srt.weight_cache.transport import VmmWeightStorage, recv_fds, send_fds
from sglang.srt.weight_cache.vmm_layout import (
    SLOT_ALIGNMENT,
    plan_vmm_pack,
    validate_vmm_layout,
)
from sglang.srt.weight_cache.vmm_transport import VmmTransport
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

CPU = torch.device("cpu")
GRANULARITY = 4096


def _cpu_storage(pointer: int, nbytes: int) -> torch.UntypedStorage:
    return torch._C._construct_storage_from_data_pointer(pointer, CPU, nbytes)


def _cpu_tensor_from_pointer(
    pointer, nbytes, *, shape=None, dtype=torch.uint8, device_id
) -> torch.Tensor:
    """Host-memory stand-in for cuda_vmm_utils.tensor_from_pointer."""
    storage = _cpu_storage(pointer, nbytes)
    return torch.empty(0, dtype=dtype).set_(storage, 0, shape or (nbytes,))


class _HostReservation:
    """Host-memory stand-in for cuda_vmm_utils.VmmReservation."""

    def __init__(
        self,
        size,
        prop,
        device_id,
        *,
        alignment=0,
        requested_address=0,
        read_only=False,
    ):
        self.size = size
        self.buffer = torch.zeros(size, dtype=torch.uint8)
        self.base = self.buffer.data_ptr()
        self.mapped = []
        self.close_calls = 0

    def map(self, offset, size, *, retain_handle):
        self.mapped.append((offset, size))
        return f"handle@{offset}"

    def close(self, *, release_handles=True):
        self.close_calls += 1


@contextlib.contextmanager
def _host_vmm(free_bytes=1 << 40):
    """Run the vmm_fd backend's packing on host memory, with ``free_bytes`` of
    free device memory."""
    with (
        mock.patch.object(cuda_vmm_utils, "VmmReservation", _HostReservation),
        mock.patch.object(transport, "tensor_from_pointer", _cpu_tensor_from_pointer),
        mock.patch("torch.cuda.synchronize"),
        mock.patch("torch.cuda.empty_cache") as empty_cache,
        mock.patch("torch.cuda.mem_get_info", return_value=(free_bytes, free_bytes)),
    ):
        yield empty_cache


def setUpModule():
    force_cuda_vmm = mock.patch.object(transport, "is_hip", return_value=False)
    force_cuda_vmm.start()
    unittest.addModuleCleanup(force_cuda_vmm.stop)


def _open_fd_count() -> int:
    return len(os.listdir("/proc/self/fd"))


def _memfds(contents):
    fds = []
    for index, data in enumerate(contents):
        fd = os.memfd_create(f"vmm-fd-test-{index}")
        os.write(fd, data)
        fds.append(fd)
    return fds


def _close_all(fds):
    for fd in fds:
        os.close(fd)


class _FdExportDriver:
    """Stand-in for the CUDA driver in the daemon's fd export: each export of a
    retained allocation handle opens a fresh memfd that names the handle."""

    CUresult = SimpleNamespace(CUDA_SUCCESS=0)
    CUmemAllocationHandleType = SimpleNamespace(
        CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR=1
    )

    def __init__(self):
        self.exported = 0  # fds opened so far

    def cuMemExportToShareableHandle(self, handle, handle_type, flags):
        self.exported += 1
        return self.CUresult.CUDA_SUCCESS, _memfds([handle.encode()])[0]


class _TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(10, 4)
        self.proj = torch.nn.Linear(4, 6)
        self.head = torch.nn.Linear(4, 10, bias=False)
        self.head.weight = self.embed.weight  # tied
        # Post-processing can leave a parameter as a transposed view.
        self.proj_t = torch.nn.Parameter(torch.randn(6, 4).t(), requires_grad=False)
        self.register_buffer("scale", torch.tensor([0.5]))
        self.register_buffer("empty", torch.empty(0, 3))
        self.register_buffer(
            "cache",
            torch.arange(12, dtype=torch.bfloat16).reshape(3, 4),
            persistent=False,
        )


def _model_tensors(model):
    state = {
        name: (param.detach(), True)
        for name, param in model.named_parameters(remove_duplicate=False)
    }
    state.update(
        (name, (buf.detach(), False))
        for name, buf in model.named_buffers(remove_duplicate=False)
    )
    return state


def _map_host_storage(client, reservation, sizes):
    client._reservation = SimpleNamespace(base=reservation.base, close=lambda: None)
    client._device = CPU
    client._alloc_sizes = list(sizes)
    client._alloc_offsets = transport._prefix_offsets(sizes)


def _slot_key(entry):
    return entry["alloc_index"], entry["offset"], entry["storage_nbytes"]


class TestVmmPackPlan(CustomTestCase):
    def _plan(self, state, max_alloc_bytes=1 << 20):
        return plan_vmm_pack(
            state,
            device=CPU,
            granularity=GRANULARITY,
            max_alloc_bytes=max_alloc_bytes,
        )

    def test_slots_are_aligned_and_inside_their_allocation(self):
        state = {
            f"t{i}": (torch.randn(n), True) for i, n in enumerate([3, 100, 1, 700])
        }
        plan = self._plan(state)
        self.assertEqual(len(plan.alloc_sizes), 1)
        self.assertEqual(plan.alloc_sizes[0] % GRANULARITY, 0)
        offsets = [plan.entries[f"t{i}"]["offset"] for i in range(4)]
        self.assertEqual(offsets, sorted(offsets))  # first-use order
        for slot in plan.slots:
            self.assertEqual(slot.offset % SLOT_ALIGNMENT, 0)
            self.assertLessEqual(
                slot.offset + slot.nbytes, plan.alloc_sizes[slot.alloc_index]
            )
        validate_vmm_layout(plan.entries, plan.alloc_sizes)

    def test_allocations_are_capped(self):
        state = {f"t{i}": (torch.zeros(256), True) for i in range(10)}  # 1 KiB each
        plan = self._plan(state, max_alloc_bytes=4096)
        self.assertEqual(
            [plan.entries[f"t{i}"]["alloc_index"] for i in range(10)],
            [0, 0, 0, 0, 1, 1, 1, 1, 2, 2],
        )
        self.assertEqual(plan.alloc_sizes, [4096, 4096, 4096])

    def test_storage_larger_than_the_cap_gets_its_own_allocation(self):
        state = {
            "small": (torch.zeros(16), True),
            "big": (torch.zeros(5000), True),  # 20000 bytes
            "after": (torch.zeros(16), True),
        }
        plan = self._plan(state, max_alloc_bytes=4096)
        self.assertEqual(
            [plan.entries[n]["alloc_index"] for n in ("small", "big", "after")],
            [0, 1, 2],
        )
        self.assertEqual(plan.alloc_sizes, [4096, 20480, 4096])

    def test_tied_and_view_tensors_share_one_slot(self):
        base = torch.arange(24, dtype=torch.float32).reshape(4, 6)
        state = {
            "w": (base, True),
            "tied": (base, True),
            "w_t": (base.t(), True),
            "row": (base[1], False),
            "as_int": (base.view(torch.int32), False),
            "other": (torch.ones(3), True),
        }
        plan = self._plan(state)
        entries = plan.entries
        shared = {_slot_key(entries[n]) for n in ("w", "tied", "w_t", "row", "as_int")}
        self.assertEqual(len(shared), 1)
        self.assertNotIn(_slot_key(entries["other"]), shared)
        self.assertEqual(len(plan.slots), 2)
        self.assertEqual(entries["w_t"]["stride"], [1, 6])
        self.assertEqual(entries["row"]["storage_offset"], 6)
        self.assertEqual(entries["as_int"]["dtype"], "int32")
        self.assertEqual(entries["w"]["storage_nbytes"], 96)

    def test_overlapping_storages_merge_into_one_slot(self):
        backing = torch.arange(64, dtype=torch.uint8)
        a = torch.empty(0, dtype=torch.uint8).set_(
            _cpu_storage(backing.data_ptr(), 48), 0, (48,)
        )
        b = torch.empty(0, dtype=torch.int16).set_(
            _cpu_storage(backing.data_ptr() + 16, 48), 0, (24,)
        )
        plan = self._plan({"a": (a, True), "b": (b, True)})
        self.assertEqual(len(plan.slots), 1)
        self.assertEqual(plan.slots[0].nbytes, 64)
        self.assertEqual(_slot_key(plan.entries["a"]), _slot_key(plan.entries["b"]))
        self.assertEqual(plan.entries["b"]["storage_offset"], 8)  # 16 bytes / int16

    def test_overlap_that_breaks_element_alignment_is_rejected(self):
        backing = torch.zeros(64, dtype=torch.uint8)
        a = torch.empty(0, dtype=torch.uint8).set_(
            _cpu_storage(backing.data_ptr(), 48), 0, (48,)
        )
        b = torch.empty(0, dtype=torch.int16).set_(
            _cpu_storage(backing.data_ptr() + 1, 48), 0, (24,)
        )
        with self.assertRaisesRegex(ValueError, "element size"):
            self._plan({"a": (a, True), "b": (b, True)})

    def test_tensor_on_another_device_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "expected cpu"):
            self._plan({"m": (torch.empty(2, device="meta"), True)})


class TestVmmExportAndImport(CustomTestCase):
    def test_round_trip(self):
        torch.manual_seed(0)
        state = _model_tensors(_TinyModel())
        names = list(state)
        expected = {name: tensor.clone() for name, (tensor, _) in state.items()}
        originals = {
            name: StorageWeakRef(tensor.untyped_storage())
            for name, (tensor, _) in state.items()
            if tensor.untyped_storage().nbytes()
        }
        storage = VmmWeightStorage(
            device=CPU, granularity=GRANULARITY, max_alloc_bytes=SLOT_ALIGNMENT
        )
        freed_at_each_empty_cache = []
        with _host_vmm() as empty_cache:
            empty_cache.side_effect = lambda: freed_at_each_empty_cache.append(
                {name for name, ref in originals.items() if ref.expired()}
            )
            entries = storage.prepare_export(state)
        self.assertFalse(state)
        reservation = storage._reservation

        self.assertEqual(list(entries), names)
        self.assertGreater(storage.num_allocations, 3)
        self.assertEqual(
            reservation.mapped,
            list(zip(storage._alloc_offsets, storage.allocation_sizes)),
        )
        self.assertEqual(storage.exported_bytes, reservation.size)

        # The cache is emptied once before packing, when the plan still holds
        # every original, and then after each allocation. Every original is
        # freed once its allocation is filled, not at the end.
        before_packing, *freed_at_each_allocation = freed_at_each_empty_cache
        self.assertEqual(before_packing, set())
        self.assertEqual(len(freed_at_each_allocation), storage.num_allocations)
        for alloc_index, freed in enumerate(freed_at_each_allocation):
            packed_so_far = {
                name
                for name in originals
                if entries[name]["alloc_index"] <= alloc_index
            }
            self.assertEqual(freed, packed_so_far)

        validate_vmm_layout(entries, storage.allocation_sizes)
        before = _open_fd_count()
        exported = _memfds([b"alloc-%d" % i for i in range(storage.num_allocations)])
        exported_inodes = [os.fstat(fd).st_ino for fd in exported]
        received_inodes = []
        client = VmmWeightStorage()

        def fake_map(fds, sizes):
            # Stand-in for import + cuMemMap: map the same host memory.
            received_inodes.extend(os.fstat(fd).st_ino for fd in fds)
            _map_host_storage(client, reservation, sizes)

        a, b = socket.socketpair()
        with (
            a,
            b,
            mock.patch.object(storage._driver, "export_fd", side_effect=exported),
            mock.patch.object(client, "_map_imported", side_effect=fake_map),
            mock.patch.object(
                transport, "tensor_from_pointer", _cpu_tensor_from_pointer
            ),
        ):
            storage.send_fds(a)
            client.receive_fds(b, storage.allocation_sizes)
            imported = {
                name: client.import_tensor(entry) for name, entry in entries.items()
            }
        self.assertEqual(received_inodes, exported_inodes)
        self.assertEqual(_open_fd_count(), before)  # both sides closed every fd

        for name in names:
            tensor = imported[name]
            self.assertEqual(tensor.shape, expected[name].shape, name)
            self.assertEqual(tensor.dtype, expected[name].dtype, name)
            self.assertEqual(tensor.stride(), expected[name].stride(), name)
            torch.testing.assert_close(tensor, expected[name], rtol=0, atol=0)
        storage_ptr = {
            name: imported[name].untyped_storage().data_ptr()
            for name in names
            if imported[name].numel()
        }
        self.assertEqual(storage_ptr["embed.weight"], storage_ptr["head.weight"])
        self.assertEqual(
            len(set(storage_ptr.values())), len(storage_ptr) - 1
        )  # only the tie shares

        client.close()
        storage.close()
        self.assertEqual(reservation.close_calls, 1)

    def test_cached_buffer_owner_is_released_before_packing(self):
        from sglang.srt.layers.rotary_embedding import factory
        from sglang.srt.weight_cache.sources.local_daemon import LocalDaemonPublisher

        model = _TinyModel()
        model_ref = weakref.ref(model)
        # Model/loader callbacks can create cycles that refcounting cannot free.
        model.python_cycle = [model]
        cached_layer = torch.nn.Module()
        cached_layer.register_buffer("view", model.cache[1], persistent=False)
        owner_ref = weakref.ref(cached_layer)
        original = StorageWeakRef(model.cache.untyped_storage())
        cache = {"example": cached_layer}
        publisher = LocalDaemonPublisher(VmmTransport(VmmWeightStorage()))
        self.addCleanup(publisher.close)
        publisher.model = model
        del model, cached_layer
        with (
            mock.patch.object(factory, "_ROPE_DICT", cache),
            mock.patch("sglang.srt.weight_cache.sources.local_daemon.current_platform"),
        ):
            publisher.get_export_transport()
        self.assertIsNone(model_ref())
        self.assertFalse(cache)
        self.assertIsNone(owner_ref())
        self.assertTrue(original.expired())
        self.assertIsNone(publisher.model)


class TestValidateVmmLayout(CustomTestCase):
    def setUp(self):
        base = torch.arange(24, dtype=torch.float32).reshape(4, 6)
        plan = plan_vmm_pack(
            {"w": (base, True), "w_t": (base.t(), True), "b": (torch.ones(3), False)},
            device=CPU,
            granularity=GRANULARITY,
            max_alloc_bytes=1 << 20,
        )
        self.entries, self.sizes = plan.entries, plan.alloc_sizes

    def _assert_rejected(self, mutate, sizes=None):
        entries = copy.deepcopy(self.entries)
        mutate(entries)
        with self.assertRaises(ValueError):
            validate_vmm_layout(entries, self.sizes if sizes is None else sizes)

    def test_rejects_bad_allocation_sizes(self):
        for sizes in ([0], [-4096], [True], "4096", None, [4096.0]):
            with self.subTest(sizes=sizes), self.assertRaises(ValueError):
                validate_vmm_layout(self.entries, sizes)

    def test_rejects_entries_outside_their_allocation(self):
        def set_field(field, value):
            return lambda entries: entries["w"].__setitem__(field, value)

        for mutate in (
            set_field("alloc_index", 1),
            set_field("alloc_index", -1),
            set_field("offset", self.sizes[0]),
            set_field("offset", 8),  # not slot-aligned
            set_field("storage_nbytes", self.sizes[0] + 1),
            set_field("storage_offset", -1),
            set_field("offset", True),
        ):
            self._assert_rejected(mutate)

    def test_rejects_a_view_larger_than_its_storage(self):
        self._assert_rejected(lambda e: e["w"].__setitem__("shape", [5, 6]))
        self._assert_rejected(lambda e: e["w_t"].__setitem__("storage_offset", 1))

    def test_rejects_malformed_views(self):
        for field, value in (
            ("dtype", "not_a_dtype"),
            ("dtype", "Tensor"),
            ("shape", [4]),
            ("stride", [6, -1]),
            ("shape", "4,6"),
            ("is_param", 1),
        ):
            with self.subTest(field=field, value=value):
                self._assert_rejected(
                    lambda e, f=field, v=value: e["w"].__setitem__(f, v)
                )
        self._assert_rejected(lambda e: e["w"].pop("stride"))

    def test_rejects_overlapping_slots(self):
        self._assert_rejected(
            lambda e: e["b"].__setitem__("offset", self.entries["w"]["offset"])
        )


class TestFdPassing(CustomTestCase):
    def test_fds_arrive_in_order(self):
        before = _open_fd_count()
        a, b = socket.socketpair()
        fds = _memfds([b"zero", b"one", b"two"])
        try:
            send_fds(a, fds)
            received = recv_fds(b, 3)
            self.assertEqual(
                [os.pread(fd, 8, 0) for fd in received], [b"zero", b"one", b"two"]
            )
            _close_all(received)
        finally:
            _close_all(fds)
            a.close()
            b.close()
        self.assertEqual(_open_fd_count(), before)

    def test_out_of_order_fd_closes_what_was_received(self):
        before = _open_fd_count()
        a, b = socket.socketpair()
        fds = _memfds([b"x", b"y"])
        try:
            transport._send_fd(a, fds[0], 0)
            transport._send_fd(a, fds[1], 5)
            with self.assertRaisesRegex(RuntimeError, "expected #1"):
                recv_fds(b, 2)
        finally:
            _close_all(fds)
            a.close()
            b.close()
        self.assertEqual(_open_fd_count(), before)

    def test_peer_hangup_closes_what_was_received(self):
        before = _open_fd_count()
        a, b = socket.socketpair()
        fds = _memfds([b"x"])
        try:
            transport._send_fd(a, fds[0], 0)
            a.close()
            with self.assertRaisesRegex(RuntimeError, "truncated"):
                recv_fds(b, 3)
        finally:
            _close_all(fds)
            b.close()
        self.assertEqual(_open_fd_count(), before)

    @staticmethod
    def _send_raw(sock, payload, fds):
        rights = array.array("i", fds).tobytes()
        sock.sendmsg([payload], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, rights)])

    def test_short_header_with_an_fd_closes_the_fd(self):
        before = _open_fd_count()
        a, b = socket.socketpair()
        fds = _memfds([b"x"])
        try:
            self._send_raw(a, b"\0", fds)  # one byte of the header, then hang up
            a.close()
            with self.assertRaisesRegex(RuntimeError, "truncated fd header: 1 <"):
                recv_fds(b, 1)
        finally:
            _close_all(fds)
            b.close()
        self.assertEqual(_open_fd_count(), before)

    def test_header_split_across_reads_still_arrives(self):
        before = _open_fd_count()
        a, b = socket.socketpair()
        fds = _memfds([b"x"])
        header = transport._FD_INDEX_STRUCT.pack(0)
        try:
            self._send_raw(a, header[:1], fds)
            a.sendall(header[1:])
            received = recv_fds(b, 1)
            self.assertEqual(os.pread(received[0], 8, 0), b"x")
            _close_all(received)
        finally:
            _close_all(fds)
            a.close()
            b.close()
        self.assertEqual(_open_fd_count(), before)

    def test_extra_fds_in_one_message_are_refused_and_closed(self):
        before = _open_fd_count()
        a, b = socket.socketpair()
        fds = _memfds([b"x", b"y"])
        try:
            self._send_raw(a, transport._FD_INDEX_STRUCT.pack(0), fds)
            with self.assertRaisesRegex(RuntimeError, "truncated|expected one fd"):
                recv_fds(b, 1)
        finally:
            _close_all(fds)
            a.close()
            b.close()
        self.assertEqual(_open_fd_count(), before)

    def test_received_fds_are_close_on_exec(self):
        a, b = socket.socketpair()
        fds = _memfds([b"x"])
        try:
            send_fds(a, fds)
            received = recv_fds(b, 1)
            self.assertFalse(os.get_inheritable(received[0]))
            _close_all(received)
        finally:
            _close_all(fds)
            a.close()
            b.close()

    def test_partial_fd_export_closes_fds_before_sending(self):
        storage = VmmWeightStorage()
        storage._handles = [1, 2]
        before = _open_fd_count()
        a, b = socket.socketpair()
        with (
            a,
            b,
            mock.patch.object(
                storage._driver,
                "export_fd",
                side_effect=[*_memfds([b"a"]), RuntimeError("export failed")],
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "export failed"):
                storage.send_fds(a)
            a.shutdown(socket.SHUT_WR)
            self.assertEqual(b.recv(1), b"")
        self.assertEqual(_open_fd_count(), before)

    def test_engine_rejects_a_bad_layout_before_reading_any_fd(self):
        plan = plan_vmm_pack(
            {"x": (torch.ones(4, dtype=torch.uint8), True)},
            device=CPU,
            granularity=GRANULARITY,
            max_alloc_bytes=GRANULARITY,
        )
        plan.entries["x"]["alloc_index"] = 3
        manifest = SnapshotManifest(
            version="v1",
            spec_digest="rank0",
            storages={
                "x": StorageMeta(
                    nbytes=4, device="cuda", device_uuid="gpu", sharing="shared_ro"
                )
            },
            source={"entries": plan.entries, "allocation_sizes": plan.alloc_sizes},
            load_diff=b"",
            attestation=b"",
        )
        reader = VmmTransport(connect=lambda: self.fail("connected before preflight"))
        with (
            mock.patch("torch.cuda.current_device", return_value=0),
            mock.patch(
                "sglang.srt.weight_cache.vmm_transport.current_platform"
            ) as platform,
        ):
            platform.get_device_uuid.return_value = "gpu"
            with self.assertRaisesRegex(ValueError, "does not fit"):
                reader.fetch(
                    manifest=manifest,
                    device=torch.device("cuda"),
                    storage=VmmWeightStorage(),
                )

    def test_engine_closes_received_fds_when_mapping_fails(self):
        before = _open_fd_count()
        a, b = socket.socketpair()
        client = VmmWeightStorage()
        with a, b:
            fds = _memfds([b"a", b"b"])
            try:
                send_fds(a, fds)
            finally:
                _close_all(fds)
            with (
                mock.patch.object(
                    client, "_map_imported", side_effect=RuntimeError("map failed")
                ),
                self.assertRaisesRegex(RuntimeError, "map failed"),
            ):
                client.receive_fds(b, [GRANULARITY, GRANULARITY])
        self.assertEqual(_open_fd_count(), before)


class TestAttachAfterAFailedAttach(CustomTestCase):
    """A broken attach must leave the same allocations available to a fresh reader."""

    def setUp(self):
        torch.manual_seed(0)
        state = _model_tensors(_TinyModel())
        self.expected = {name: t.clone() for name, (t, _) in state.items()}
        self.storage = VmmWeightStorage(
            device=CPU, granularity=GRANULARITY, max_alloc_bytes=SLOT_ALIGNMENT
        )
        self.addCleanup(self.storage.close)
        self.enterContext(_host_vmm())
        self.entries = self.storage.prepare_export(state)
        self.driver = _FdExportDriver()
        self.enterContext(
            mock.patch.object(
                cuda_vmm_utils, "_get_cuda_driver", return_value=self.driver
            )
        )

    def _attach(self, break_off=None):
        sender, receiver = socket.socketpair()
        client = VmmWeightStorage()
        half = self.storage.num_allocations // 2
        send_fd = transport._send_fd

        def send_until_disconnect(sock, fd, index):
            if index == half:
                _close_all(recv_fds(receiver, half))
                receiver.close()
            send_fd(sock, fd, index)

        def map_imported(fds, sizes):
            if break_off == "mapping_fails":
                raise RuntimeError("map failed")
            self.assertEqual(
                [os.pread(fd, 64, 0).decode() for fd in fds], self.storage._handles
            )
            _map_host_storage(client, self.storage._reservation, sizes)

        with sender, receiver, contextlib.closing(client):
            if break_off == "before_send":
                receiver.close()
                with self.assertRaises(OSError):
                    self.storage.send_fds(sender)
                return
            if break_off == "midway_through_fds":
                with (
                    mock.patch.object(transport, "_send_fd", send_until_disconnect),
                    self.assertRaises(OSError),
                ):
                    self.storage.send_fds(sender)
                return
            self.storage.send_fds(sender)
            if break_off == "after_send":
                return
            with mock.patch.object(client, "_map_imported", side_effect=map_imported):
                if break_off == "mapping_fails":
                    with self.assertRaisesRegex(RuntimeError, "map failed"):
                        client.receive_fds(receiver, self.storage.allocation_sizes)
                    return
                client.receive_fds(receiver, self.storage.allocation_sizes)
            if break_off == "after_mapping":
                return
            return {
                name: client.import_tensor(entry).clone()
                for name, entry in self.entries.items()
            }

    def test_a_failed_attachment_is_followed_by_a_healthy_one(self):
        handles = list(self.storage._handles)
        self.assertGreater(len(handles), 1)
        before = _open_fd_count()
        for break_off in (
            "before_send",
            "midway_through_fds",
            "after_send",
            "mapping_fails",
            "after_mapping",
        ):
            with self.subTest(break_off=break_off):
                exported = self.driver.exported
                self._attach(break_off)
                self.assertEqual(self.driver.exported - exported, len(handles))
                self.assertEqual(_open_fd_count(), before)

                imported = self._attach()
                self.assertEqual(_open_fd_count(), before)
                self.assertEqual(self.storage._handles, handles)
                self.assertEqual(set(imported), set(self.expected))
                for name, tensor in self.expected.items():
                    torch.testing.assert_close(imported[name], tensor, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
