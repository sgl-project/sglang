# SPDX-License-Identifier: Apache-2.0
"""The VMM snapshot wire contract, including private copies and preflight."""

import socket
import unittest
from unittest import mock

import torch

from sglang.srt.weight_cache.protocol import PROTOCOL_VERSION, recv_msg, send_msg
from sglang.srt.weight_cache.schema import SnapshotManifest, StorageMeta
from sglang.srt.weight_cache.transport import VmmWeightStorage
from sglang.srt.weight_cache.vmm_layout import plan_vmm_pack
from sglang.srt.weight_cache.vmm_transport import VmmTransport, _check_layout
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestVmmTransport(CustomTestCase):
    def setUp(self):
        self.storage = mock.create_autospec(VmmWeightStorage, instance=True)
        self.storage.allocation_sizes = []
        self.storage.prepare_export.return_value = {}
        self.owner = VmmTransport(self.storage)
        self.meta = StorageMeta(nbytes=4, device="cpu")
        self.data = torch.arange(4, dtype=torch.uint8)
        with (
            mock.patch("torch.cuda.current_device", return_value=0),
            mock.patch(
                "sglang.srt.weight_cache.vmm_transport.current_platform"
            ) as platform,
        ):
            platform.get_device_uuid.return_value = "gpu"
            source = self.owner.publish(
                storages={"0": self.data}, storages_meta={"0": self.meta}
            )
        self.manifest = SnapshotManifest(
            version="v1",
            spec_digest="rank0",
            storages={"0": self.meta},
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

    def fetch(self, *, version="v1", truncate=False):
        client, server = socket.socketpair()
        reader = VmmTransport(self.storage, connect=lambda: client)
        with client, server, mock.patch.object(reader, "check_manifest"):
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
            result = reader.fetch(manifest=self.manifest, device=torch.device("cuda"))
            self.assertEqual(recv_msg(server)["type"], "handshake")
            req = recv_msg(server)
            self.assertEqual((req["version"], req["spec_digest"]), ("v1", "rank0"))
            self.assertFalse(reader.zero_copy)
            reader.close()
            return result["0"]

    def test_private_bytes_are_frozen_and_independent(self):
        self.data.zero_()
        first = self.fetch()
        first.zero_()
        self.assertEqual(self.fetch().tolist(), [0, 1, 2, 3])

    def test_replacement_precedes_fd_import(self):
        with self.assertRaisesRegex(RuntimeError, "changed"):
            self.fetch(version="v2")
        self.storage.receive_fds.assert_not_called()

    def test_truncated_private_bytes(self):
        with self.assertRaisesRegex(ConnectionError, "Truncated"):
            self.fetch(truncate=True)


if __name__ == "__main__":
    unittest.main()
