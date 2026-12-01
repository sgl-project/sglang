"""The cache daemon's transports behind the snapshot loader's interface
(weight_cache/transport.py: TorchIpcTransport, VmmFdTransport): what a reader
fetches for a manifest, which storages it maps and which it copies."""

import contextlib
import os
import socket
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.utils import cuda_vmm_utils
from sglang.srt.weight_cache import transport
from sglang.srt.weight_cache.protocol import send_msg
from sglang.srt.weight_cache.schema import SnapshotManifest, StorageMeta
from sglang.srt.weight_cache.transport import (
    TorchIpcTransport,
    VmmFdTransport,
    VmmFdTransportBackend,
    _place_fetched,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


CPU = torch.device("cpu")
GRANULARITY = 4096


def _cpu_tensor_from_pointer(
    pointer, nbytes, *, shape=None, dtype=torch.uint8, device_id
) -> torch.Tensor:
    """Host-memory stand-in for cuda_vmm_utils.tensor_from_pointer."""
    storage = torch._C._construct_storage_from_data_pointer(pointer, CPU, nbytes)
    return torch.empty(0, dtype=dtype).set_(storage, 0, shape or (nbytes,))


class _HostReservation:
    """Host-memory stand-in for cuda_vmm_utils.VmmReservation."""

    def __init__(self, size, prop, device_id, *, alignment=0, requested_address=0):
        self.size = size
        self.buffer = torch.zeros(size, dtype=torch.uint8)
        self.base = self.buffer.data_ptr()

    def map(self, offset, size, *, retain_handle):
        return f"handle@{offset}"

    def close(self, *, release_handles=True):
        pass


@contextlib.contextmanager
def _host_vmm():
    """The vmm_fd backend's packing and views on host memory."""
    with (
        mock.patch.object(cuda_vmm_utils, "VmmReservation", _HostReservation),
        mock.patch.object(
            cuda_vmm_utils, "tensor_from_pointer", _cpu_tensor_from_pointer
        ),
        mock.patch("torch.cuda.synchronize"),
        mock.patch("torch.cuda.empty_cache"),
        mock.patch("torch.cuda.mem_get_info", return_value=(1 << 40, 1 << 40)),
    ):
        yield


def _memfds(count):
    fds = []
    for index in range(count):
        fd = os.memfd_create(f"snapshot-transport-test-{index}")
        os.write(fd, b"alloc-%d" % index)
        fds.append(fd)
    return fds


def _open_fd_count() -> int:
    return len(os.listdir("/proc/self/fd"))


def _manifest(storages):
    return SnapshotManifest(
        version="v",
        spec_digest="s",
        storages=storages,
        load_diff=b"",
        policy_digest=b"",
        attestation=b"",
        source={},
    )


class TestPlaceFetched(CustomTestCase):
    def test_shared_storages_of_this_device_stay_mapped_and_others_are_copied(self):
        shared = torch.arange(8, dtype=torch.uint8)
        private = torch.arange(4, dtype=torch.uint8)
        elsewhere = torch.arange(2, dtype=torch.uint8)
        manifest = _manifest(
            {
                "0": StorageMeta(nbytes=8, device="cpu", sharing="shared_ro"),
                "1": StorageMeta(nbytes=4, device="cpu"),
                "2": StorageMeta(nbytes=3, device="cpu"),
                # Shared on another GPU: this rank cannot map it.
                "3": StorageMeta(
                    nbytes=2, device="cuda", device_uuid="other", sharing="shared_ro"
                ),
            }
        )
        out, mapped = _place_fetched(
            manifest, {"0": shared, "1": private, "3": elsewhere}, {"2": b"abc"}, CPU
        )
        self.assertTrue(mapped)
        self.assertIs(out["0"], shared)
        for name, source in (("1", private), ("3", elsewhere)):
            self.assertNotEqual(out[name].data_ptr(), source.data_ptr())
            self.assertTrue(torch.equal(out[name], source))
            self.assertEqual(out[name].device, CPU)
        self.assertEqual(bytes(out["2"].tolist()), b"abc")

    def test_a_view_that_repeats_bytes_is_refused_before_any_copy(self):
        manifest = _manifest({"0": StorageMeta(nbytes=8, device="cpu")})
        repeated = torch.zeros(1, dtype=torch.uint8).expand(8)  # stride 0
        with (
            mock.patch.object(torch.Tensor, "to", side_effect=AssertionError("copied")),
            self.assertRaisesRegex(RuntimeError, "not 8 bytes"),
        ):
            _place_fetched(manifest, {"0": repeated}, {}, CPU)

    def test_missing_or_wrong_sized_storages_are_refused(self):
        manifest = _manifest({"0": StorageMeta(nbytes=8, device="cpu")})
        for imported, host in (({}, {}), ({}, {"0": b"short"})):
            with self.subTest(host=host), self.assertRaises(RuntimeError):
                _place_fetched(manifest, imported, host, CPU)

    def test_a_storage_whose_digest_differs_is_refused(self):
        from sglang.srt.weight_cache.load_diff_format import storage_digests

        data = torch.arange(16, dtype=torch.uint8)
        (digest,) = storage_digests([data])
        for want, ok in (
            (f"blake3:{digest.hex()}", True),
            (f"blake3:{bytes(32).hex()}", False),
            (f"sha256:{digest.hex()}", False),
        ):
            manifest = _manifest(
                {"0": StorageMeta(nbytes=16, device="cpu", digest=want)}
            )
            with self.subTest(ok=ok):
                if ok:
                    _place_fetched(manifest, {}, {"0": bytes(data.tolist())}, CPU)
                else:
                    with self.assertRaises(RuntimeError):
                        _place_fetched(manifest, {}, {"0": bytes(data.tolist())}, CPU)


class TestTorchIpcTransport(CustomTestCase):
    def test_a_reader_fetches_what_the_owner_published(self):
        owner = TorchIpcTransport()
        storages = {"0": torch.arange(16, dtype=torch.uint8)}
        self.assertEqual(owner.publish(storages=storages), {"kind": "torch_ipc"})
        manifest = _manifest({"0": StorageMeta(nbytes=16, device="cpu")})

        def request():
            mine, theirs = socket.socketpair()
            threading.Thread(target=owner.send_payload, args=(theirs,)).start()
            return mine

        reader = TorchIpcTransport(request)
        fetched = reader.fetch(manifest=manifest, device=torch.device("cpu"))
        self.assertTrue(torch.equal(fetched["0"], torch.arange(16, dtype=torch.uint8)))
        self.assertFalse(reader.zero_copy)  # host storages are copies

    def test_a_payload_other_than_the_manifest_is_refused_before_any_handle_opens(self):
        manifest = _manifest({"0": StorageMeta(nbytes=4, device="cpu")})
        for payload in (
            {"handles": {}, "bytes": {"0": b"abcd", "1": b"more"}},  # another storage
            {"handles": {}, "bytes": {}},  # a storage missing
            {"handles": {"0": "handle"}, "bytes": {"0": b"abcd"}},  # twice
            {"handles": {}, "bytes": {"0": 4 << 20}},  # not bytes
            {"handles": {}, "bytes": {"0": b"abc"}},  # another size
            {"handles": [], "bytes": {}},
        ):

            def request():
                mine, theirs = socket.socketpair()
                with theirs:
                    send_msg(theirs, payload)
                return mine

            with (
                self.subTest(payload=payload),
                mock.patch.object(
                    transport.MultiprocessingSerializer,
                    "deserialize",
                    side_effect=AssertionError("opened a handle"),
                ),
                self.assertRaises(RuntimeError),
            ):
                TorchIpcTransport(request).fetch(manifest=manifest, device=CPU)

    def test_a_storage_cuda_ipc_cannot_export_fails_its_publication(self):
        storage = torch.arange(16, dtype=torch.uint8)
        with (
            mock.patch.object(transport, "_on_host", return_value=False),
            mock.patch.object(
                transport.MultiprocessingSerializer,
                "serialize",
                side_effect=RuntimeError("invalid device pointer"),
            ),
            self.assertRaisesRegex(RuntimeError, "invalid device pointer"),
        ):
            TorchIpcTransport().publish(storages={"0": storage})


class TestVmmFdTransport(CustomTestCase):
    def test_a_reader_maps_the_owners_allocations_read_only(self):
        owner_backend = VmmFdTransportBackend(device=CPU, granularity=GRANULARITY)
        owner = VmmFdTransport(backend=owner_backend)
        shared = (torch.arange(5000) % 251).to(torch.uint8)
        private = torch.full((100,), 7, dtype=torch.uint8)
        host = torch.tensor(list(b"abc"), dtype=torch.uint8)
        expected = {"0": shared.clone(), "1": private.clone(), "2": host.clone()}
        storages = {"0": shared, "1": private, "2": host}
        with _host_vmm(), mock.patch.object(transport, "_on_host", lambda t: t is host):
            self.assertEqual(owner.publish(storages=storages), {"kind": "vmm_fd"})
        self.assertEqual(storages, {})  # packing consumed them
        manifest = _manifest(
            {
                "0": StorageMeta(nbytes=5000, device="cuda", sharing="shared_ro"),
                "1": StorageMeta(nbytes=100, device="cuda"),
                "2": StorageMeta(nbytes=3, device="cpu"),
            }
        )
        mapped_read_only = []

        def fake_map(backend, fds, sizes):
            # Stand-in for import + cuMemMap: the owner's host memory.
            mapped_read_only.append(backend.read_only)
            backend._reservation = SimpleNamespace(
                base=owner_backend._reservation.base, close=lambda: None
            )
            backend._device = CPU
            backend._alloc_sizes = list(sizes)
            backend._alloc_offsets = transport._prefix_offsets(sizes)

        def request():
            mine, theirs = socket.socketpair()

            def serve():
                with theirs:
                    owner.send_payload(theirs)

            threading.Thread(target=serve).start()
            return mine

        before = _open_fd_count()
        with (
            mock.patch.object(
                owner_backend,
                "_export_fds",
                side_effect=lambda: _memfds(len(owner_backend._alloc_sizes)),
            ),
            mock.patch.object(
                VmmFdTransportBackend,
                "_map_imported",
                autospec=True,
                side_effect=fake_map,
            ),
            mock.patch.object(
                cuda_vmm_utils, "tensor_from_pointer", _cpu_tensor_from_pointer
            ),
        ):
            reader = VmmFdTransport(request)
            fetched = reader.fetch(manifest=manifest, device=CPU)
        self.assertEqual(mapped_read_only, [True])
        self.assertTrue(reader.zero_copy)
        for name, tensor in expected.items():
            self.assertTrue(torch.equal(fetched[name], tensor), name)
        base = owner_backend._reservation.base
        end = base + owner_backend._reservation.size
        # Shared: the owner's memory. Private: this process's copy.
        self.assertTrue(base <= fetched["0"].data_ptr() < end)
        self.assertFalse(base <= fetched["1"].data_ptr() < end)
        self.assertEqual(_open_fd_count(), before)  # every fd closed

    def test_an_entry_that_is_not_one_run_of_bytes_is_refused_before_any_fd(self):
        entry = {
            "alloc_index": 0,
            "offset": 0,
            "storage_nbytes": 1,
            "storage_offset": 0,
            "shape": [1 << 22],
            "stride": [0],
            "dtype": "uint8",
            "is_param": True,
        }
        backend = VmmFdTransportBackend()
        backend._alloc_sizes = [GRANULARITY]
        owner = VmmFdTransport(backend=backend)
        owner._entries = {"x": entry}
        before = _open_fd_count()
        mine, theirs = socket.socketpair()
        with mock.patch.object(backend, "_export_fds", return_value=_memfds(1)):
            owner.send_payload(theirs)
        theirs.close()
        manifest = _manifest({"x": StorageMeta(nbytes=1, device="cuda")})
        with (
            mock.patch.object(VmmFdTransportBackend, "_map_imported") as mapped,
            self.assertRaises((RuntimeError, ValueError)),
        ):
            VmmFdTransport(lambda: mine).fetch(manifest=manifest, device=CPU)
        mapped.assert_not_called()
        self.assertEqual(_open_fd_count(), before)

    def test_storages_at_another_size_than_the_manifests_are_refused_before_any_fd(
        self,
    ):
        entry = {
            "alloc_index": 0,
            "offset": 0,
            "storage_nbytes": 4,
            "storage_offset": 0,
            "shape": [4],
            "stride": [1],
            "dtype": "uint8",
            "is_param": True,
        }
        backend = VmmFdTransportBackend()
        backend._alloc_sizes = [GRANULARITY]
        owner = VmmFdTransport(backend=backend)
        owner._entries = {"x": entry}
        before = _open_fd_count()
        mine, theirs = socket.socketpair()
        with mock.patch.object(backend, "_export_fds", return_value=_memfds(1)):
            owner.send_payload(theirs)
        theirs.close()
        manifest = _manifest({"x": StorageMeta(nbytes=8, device="cuda")})
        with (
            mock.patch.object(VmmFdTransportBackend, "_map_imported") as mapped,
            self.assertRaisesRegex(RuntimeError, "not 8 bytes"),
        ):
            VmmFdTransport(lambda: mine).fetch(manifest=manifest, device=CPU)
        mapped.assert_not_called()
        self.assertEqual(_open_fd_count(), before)  # the queued fd was dropped


if __name__ == "__main__":
    unittest.main()
