# SPDX-License-Identifier: Apache-2.0
"""The VMM snapshot wire contract, including private copies and preflight."""

import os
import socket
import unittest
from unittest import mock

import torch
from test_weight_cache_vmm_fd import (
    CPU,
    GRANULARITY,
    _FdExportDriver,
    _host_vmm,
    _open_fd_count,
)

from sglang.srt.utils import cuda_vmm_utils
from sglang.srt.weight_cache.protocol import PROTOCOL_VERSION, recv_msg, send_msg
from sglang.srt.weight_cache.schema import SnapshotManifest, StorageMeta
from sglang.srt.weight_cache.transports import ipc as transport
from sglang.srt.weight_cache.transports.ipc import VmmWeightStorage
from sglang.srt.weight_cache.transports.vmm import VmmTransport, _check_layout
from sglang.srt.weight_cache.vmm_layout import plan_vmm_pack
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestVmmTransport(CustomTestCase):
    def setUp(self):
        self.enterContext(mock.patch.object(transport, "is_hip", return_value=False))
        self.enterContext(mock.patch("torch.cuda.current_device", return_value=0))
        platform = self.enterContext(
            mock.patch("sglang.srt.weight_cache.transports.vmm.current_platform")
        )
        platform.get_device_uuid.return_value = "gpu"
        self.owner = VmmTransport(
            VmmWeightStorage(device=torch.device("cuda", 0), granularity=GRANULARITY)
        )
        self.addCleanup(self.owner.close)
        self.meta = StorageMeta(nbytes=4, device="cpu")
        self.data = torch.arange(4, dtype=torch.uint8)

    def new_storage(self):
        storage = VmmWeightStorage()
        self.addCleanup(storage.close)
        return storage

    def publish(self, shared=None):
        storages = {"0": self.data}
        metadata = {"0": self.meta}
        if shared is not None:
            storages["1"] = shared
            metadata["1"] = StorageMeta(
                nbytes=shared.numel(),
                device="cuda",
                device_uuid="gpu",
                sharing="shared_ro",
            )
        source = self.owner.publish(storages=storages, storages_meta=metadata)
        self.manifest = SnapshotManifest(
            version="v1",
            spec_digest="rank0",
            storages=metadata,
            source=source,
            load_diff=b"",
            attestation=b"",
        )

    def test_layout_matches_whole_storage_and_gpu(self):
        plan = plan_vmm_pack(
            {"a": (self.data, True)},
            device=torch.device("cpu"),
            granularity=512,
            max_alloc_bytes=512,
        )
        source = dict(entries=plan.entries, allocation_sizes=plan.alloc_sizes)
        shared = StorageMeta(
            nbytes=4, device="cuda", device_uuid="gpu", sharing="shared_ro"
        )
        _check_layout(source, {"a": shared}, "gpu")
        with self.assertRaisesRegex(ValueError, "another GPU"):
            _check_layout(source, {"a": shared}, "other")
        with self.assertRaisesRegex(ValueError, "keys"):
            _check_layout(source, {"a": self.meta}, "gpu")
        plan.entries["b"] = plan.entries["a"]
        with self.assertRaisesRegex(ValueError, "unique"):
            _check_layout(source, {"a": shared, "b": shared}, "gpu")
        del plan.entries["b"]
        plan.entries["a"]["shape"] = [3]
        with self.assertRaisesRegex(ValueError, "unique"):
            _check_layout(source, {"a": shared}, "gpu")

    def fetch(self, storage, *, version="v1", truncate=False):
        client, server = socket.socketpair()
        reader = VmmTransport(connect=lambda: client)
        self.addCleanup(reader.close)
        with client, server:
            send_msg(
                server,
                dict(
                    status="ok",
                    protocol_version=PROTOCOL_VERSION,
                    publication_id=version,
                    transport_backend="vmm_fd",
                ),
            )
            if version == "v1":
                send_msg(server, dict(status="ok", version=version))
                if not truncate:
                    self.owner.send(server)
            server.shutdown(socket.SHUT_WR)
            result = reader.fetch(
                manifest=self.manifest,
                device=torch.device("cuda"),
                storage=storage,
            )
            self.assertEqual(recv_msg(server)["type"], "handshake")
            req = recv_msg(server)
            self.assertEqual((req["version"], req["spec_digest"]), ("v1", "rank0"))
            return reader, result

    def test_private_bytes_are_frozen_and_independent(self):
        self.publish()
        self.data.zero_()
        reader, first = self.fetch(self.new_storage())
        self.assertFalse(reader.zero_copy)
        first["0"].zero_()
        _, second = self.fetch(self.new_storage())
        self.assertEqual(second["0"].tolist(), [0, 1, 2, 3])

    def publish_shared(self):
        # Report a CUDA device to publish, keeping the underlying storage on CPU.
        class CudaBytes(torch.Tensor):
            device = torch.device("cuda", 0)

        self.enterContext(_host_vmm())
        self.enterContext(
            mock.patch.object(
                cuda_vmm_utils, "_get_cuda_driver", return_value=_FdExportDriver()
            )
        )
        self.publish((self.data + 10).as_subclass(CudaBytes))

    def test_shared_mapping_outlives_reader(self):
        self.publish_shared()
        self.assertEqual(set(self.manifest.source["entries"]), {"1"})
        packed = self.owner.storage._reservation
        mapping = mock.Mock(base=packed.base)
        storage = self.new_storage()

        def map_imported(fds, sizes):
            (fd,) = fds
            self.assertEqual(os.pread(fd, 32, 0), b"handle@0")
            self.assertEqual(sizes, [GRANULARITY])
            storage._reservation = mapping
            storage._device = CPU
            storage._alloc_sizes = list(sizes)
            storage._alloc_offsets = [0]

        before = _open_fd_count()
        with mock.patch.object(storage, "_map_imported", side_effect=map_imported):
            reader, result = self.fetch(storage)
        self.assertEqual(_open_fd_count(), before)
        self.assertTrue(reader.zero_copy)
        self.assertEqual(reader.preloaded_weights_bytes, GRANULARITY)
        reader.close()
        reader.close()
        mapping.close.assert_not_called()
        self.assertFalse(reader.zero_copy)
        self.assertEqual(reader.preloaded_weights_bytes, 0)
        self.assertEqual(result["1"].data_ptr(), packed.base)
        self.assertEqual(result["1"].tolist(), [10, 11, 12, 13])
        self.assertEqual(result["0"].tolist(), [0, 1, 2, 3])
        del result
        storage.close()
        mapping.close.assert_called_once_with()
        self.assertEqual(packed.close_calls, 0)
        self.owner.close()
        self.assertEqual(packed.close_calls, 1)

    def test_partial_import_releases_previous_handle(self):
        storage = self.new_storage()
        with mock.patch.object(storage, "_driver") as driver:
            driver.import_fd.side_effect = ["first", RuntimeError("import failed")]
            with self.assertRaisesRegex(RuntimeError, "import failed"):
                storage._map_imported([10, 11], [GRANULARITY, GRANULARITY])
            driver.release.assert_called_once_with("first")
            driver.reserve.assert_not_called()

    def test_map_failure_releases_imported_handle_and_fds(self):
        self.publish_shared()
        storage = self.new_storage()
        before = _open_fd_count()
        with mock.patch.object(storage, "_driver") as driver:
            driver.granularity.return_value = GRANULARITY
            mapping = driver.reserve.return_value
            mapping.map_existing.side_effect = RuntimeError("map failed")
            with self.assertRaisesRegex(RuntimeError, "map failed"):
                self.fetch(storage)
            driver.release.assert_called_once_with(driver.import_fd.return_value)
            storage.close()
            mapping.close.assert_called_once_with()
        self.assertEqual(_open_fd_count(), before)
        self.assertEqual(self.owner.storage._reservation.close_calls, 0)

    def test_failure_after_mapping_leaves_cleanup_to_caller(self):
        self.publish_shared()
        storage = self.new_storage()
        before = _open_fd_count()
        with (
            mock.patch.object(storage, "_driver") as driver,
            mock.patch.object(
                storage, "import_tensor", side_effect=RuntimeError("view failed")
            ),
        ):
            driver.granularity.return_value = GRANULARITY
            mapping = driver.reserve.return_value
            mapping.base = 0x1000
            with self.assertRaisesRegex(RuntimeError, "view failed"):
                self.fetch(storage)
            driver.release.assert_called_once_with(driver.import_fd.return_value)
            mapping.close.assert_not_called()
            storage.close()
            mapping.close.assert_called_once_with()
        self.assertEqual(_open_fd_count(), before)

    def test_replacement_precedes_fd_import(self):
        self.publish()
        storage = self.new_storage()
        with (
            mock.patch.object(storage, "receive_fds") as receive_fds,
            self.assertRaisesRegex(RuntimeError, "changed"),
        ):
            self.fetch(storage, version="v2")
        receive_fds.assert_not_called()

    def test_truncated_private_bytes(self):
        self.publish()
        with self.assertRaisesRegex(ConnectionError, "Truncated"):
            self.fetch(self.new_storage(), truncate=True)


if __name__ == "__main__":
    unittest.main()
