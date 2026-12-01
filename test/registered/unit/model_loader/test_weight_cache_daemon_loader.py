"""The cache daemon as a snapshot source (weight_cache/daemon_loader.py): what
an engine's lookup gets from the daemon's socket, and what the daemon shows."""

import contextlib
import os
import socket
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

import msgspec
import torch

from sglang.srt.configs.device_config import DeviceConfig
from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.weight_cache import daemon_loader
from sglang.srt.weight_cache.daemon import WeightCacheDaemon
from sglang.srt.weight_cache.daemon_loader import CacheDaemonLoader, DaemonRegistry
from sglang.srt.weight_cache.protocol import recv_msg, send_msg
from sglang.srt.weight_cache.schema import SnapshotManifest, StorageMeta
from sglang.srt.weight_cache.snapshot_loader import Found, SnapshotLoader
from sglang.srt.weight_cache.transport import TorchIpcTransport
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_CPU = DeviceConfig("cpu")
_BYTES = torch.arange(16, dtype=torch.uint8)


def _manifest(version="v1"):
    return SnapshotManifest(
        version=version,
        spec_digest="tag",
        storages={"0": StorageMeta(nbytes=16, device="cpu")},
        load_diff=b"",
        policy_digest=b"",
        attestation=b"",
        source={"kind": "torch_ipc"},
    )


def _published_daemon():
    """A daemon that published one version of tag "tag" under group tag "group"."""
    registry = DaemonRegistry()
    transport = TorchIpcTransport()
    transport.publish(storages={"0": _BYTES.clone()})
    registry.stage("tag", _manifest(), transport)
    registry.show("group", "v1")
    daemon = WeightCacheDaemon.__new__(WeightCacheDaemon)
    daemon.gpu_id = 0
    daemon.registry = registry
    daemon.config = {"model_arch": "Daemon"}
    daemon.transport_name = "torch_ipc"
    daemon.packings = {"proj.weight": "nvfp4-swizzle"}
    daemon.preloaded_weights_bytes = 1 << 20
    return daemon


@contextlib.contextmanager
def _serving(daemon):
    """The daemon's own request handler on a Unix socket; yields its path."""
    root = tempfile.mkdtemp(prefix="wcdl", dir="/tmp")
    path = os.path.join(root, "daemon.sock")
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(path)
    server.listen(8)
    server.settimeout(0.1)
    stop = threading.Event()

    def serve():
        while not stop.is_set():
            try:
                conn, _ = server.accept()
            except socket.timeout:
                continue
            with conn:
                daemon._handle_connection(conn)

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        yield path
    finally:
        stop.set()
        thread.join()
        server.close()
        os.unlink(path)
        os.rmdir(root)


def _reader(path, mode="client"):
    return CacheDaemonLoader(
        LoadConfig(weight_cache_socket=path, weight_cache_mode=mode)
    )


class TestEngineLookup(CustomTestCase):
    def test_the_engine_fetches_the_version_the_daemon_shows(self):
        with _serving(_published_daemon()) as path:
            reader = _reader(path)
            found = reader._find(tag="tag", group_tag="group", device_config=_CPU)
            self.assertIsInstance(found, Found)
            self.assertEqual(found.manifest, _manifest())
            fetched = found.transport.fetch(manifest=found.manifest, device=_CPU.device)
        self.assertTrue(torch.equal(fetched["0"], _BYTES))
        self.assertEqual(reader._served["preloaded_weights_bytes"], 1 << 20)
        self.assertEqual(reader._served["packings"], {"proj.weight": "nvfp4-swizzle"})

    def test_another_load_is_refused_with_the_fields_that_differ(self):
        with _serving(_published_daemon()) as path:
            reader = _reader(path)
            reader._spec = {"model_arch": "Engine"}
            with self.assertRaisesRegex(RuntimeError, "model_arch"):
                reader._find(tag="other", group_tag="group", device_config=_CPU)

    def test_no_daemon_means_disk_in_client_mode_and_an_error_in_daemon_mode(self):
        path = os.path.join(tempfile.gettempdir(), "no-such-weight-cache.sock")
        self.assertIsNone(
            _reader(path)._find(tag="tag", group_tag="group", device_config=_CPU)
        )
        with self.assertRaisesRegex(RuntimeError, "daemon mode"):
            _reader(path, mode="daemon")._find(
                tag="tag", group_tag="group", device_config=_CPU
            )

    def test_a_fetch_of_a_version_the_daemon_does_not_show_is_refused(self):
        daemon = _published_daemon()
        with _serving(daemon) as path:
            reader = _reader(path)
            found = reader._find(tag="tag", group_tag="group", device_config=_CPU)
            daemon.registry.retract("group", "v1")
            with self.assertRaisesRegex(RuntimeError, "did not send version"):
                found.transport.fetch(manifest=found.manifest, device=_CPU.device)

    def test_a_raw_load_next_to_a_daemon_is_refused(self):
        with _serving(_published_daemon()) as path:
            with self.assertRaisesRegex(RuntimeError, "a second copy"):
                _reader(path)._check_raw_fallback(spec=None, device_config=_CPU)
        _reader(path)._check_raw_fallback(spec=None, device_config=_CPU)  # gone

    def test_weights_laid_out_by_other_kernels_are_refused(self):
        reader = _reader("unused")
        reader._served = {"packings": {"proj.weight": "nvfp4-swizzle"}}
        skeleton = torch.nn.Linear(2, 2)
        read = []

        def preflight(self, *, model_config, manifest):
            self._prepared_snapshot = (skeleton, None)

        def packings(model):
            read.append(model)
            return {"proj.weight": "plain"}

        with (
            mock.patch.object(SnapshotLoader, "_preflight", preflight),
            mock.patch.object(daemon_loader, "post_load_packings", packings),
            self.assertRaisesRegex(RuntimeError, "proj.weight"),
        ):
            reader._preflight(model_config=None, manifest=None)
        # Read on the engine's own skeleton, before anything is installed in it.
        self.assertEqual(read, [skeleton])

    def test_only_a_daemon_in_this_pid_namespace_is_watched(self):
        # Its pid names another process, or none, in another namespace.
        model = torch.nn.Linear(1, 1)

        def load(self, *, model_config, device_config):
            self.origin = daemon_loader.WeightsOrigin.ZERO_COPY
            return model

        for namespace, watched in (
            (daemon_loader._pid_namespace(), True),
            (12345, False),
            (None, False),
        ):
            reader = _reader("unused")
            reader._served = {
                "version": "v1",
                "transport": "torch_ipc",
                "pid": os.getpid(),
                "pid_namespace": namespace,
                "packings": {},
                "preloaded_weights_bytes": 1,
            }
            with (
                self.subTest(namespace=namespace),
                mock.patch.object(SnapshotLoader, "load_model", load),
                mock.patch.object(daemon_loader, "_watch_daemon") as watch,
            ):
                reader.load_model(model_config=None, device_config=_CPU)
            self.assertEqual(watch.called, watched)

    def test_a_lookup_or_fetch_needs_the_handshake(self):
        daemon = _published_daemon()
        for request in (
            {"type": "lookup", "tag": "tag", "group_tag": "group"},
            {"type": "fetch", "tag": "tag", "version": "v1"},
        ):
            mine, theirs = socket.socketpair()
            with mine, theirs:
                send_msg(mine, request)
                daemon._handle_connection(theirs)
                reply = recv_msg(mine)
            with self.subTest(request=request["type"]):
                self.assertEqual(reply["status"], "protocol_mismatch")

    def test_daemon_mode_never_loads_raw_next_to_its_daemon(self):
        path = os.path.join(tempfile.gettempdir(), "no-such-weight-cache.sock")
        with self.assertRaisesRegex(RuntimeError, "a second copy"):
            _reader(path, mode="daemon")._check_raw_fallback(
                spec=None, device_config=_CPU
            )


class TestDaemonPublishes(CustomTestCase):
    def test_every_daemon_shows_the_version_once_the_load_published_it(self):
        manifest = _manifest()
        spec = SimpleNamespace(
            digest=lambda include_rank=True: "tag" if include_rank else "group"
        )

        def publish(self, *, exported, transport, group):
            # A non-leader rank: it stages; the leader announces.
            self._stage(tag="tag", manifest=manifest)
            return manifest

        registry = DaemonRegistry()
        owner = CacheDaemonLoader(LoadConfig(), owner=True, registry=registry)
        owner._prepared_spec = spec
        transport = TorchIpcTransport()
        with mock.patch.object(SnapshotLoader, "publish_snapshot", publish):
            owner.publish_snapshot(
                exported=None,
                transport=transport,
                group=SimpleNamespace(rank_in_group=1, world_size=2),
            )
        self.assertIs(registry.find("tag", "group"), manifest)
        self.assertIs(registry.transport("tag", "v1"), transport)

    def test_a_lookup_answer_over_the_cap_is_not_staged(self):
        # Staging runs before the vote that precedes the announcement: an
        # answer no engine could read stops every rank before anything shows.
        registry = DaemonRegistry()
        owner = CacheDaemonLoader(LoadConfig(), owner=True, registry=registry)
        owner._owner_transport = TorchIpcTransport()
        big = msgspec.structs.replace(_manifest(), load_diff=bytes(4096))
        owner.answer_fields_bytes = 1 << 20  # the daemon's fields beside the manifest
        cap = daemon_loader._LOOKUP_ANSWER_MARGIN + (1 << 20) + 1024
        with (
            mock.patch.object(daemon_loader, "MAX_MSG_SIZE", cap),
            self.assertRaisesRegex(RuntimeError, "message cap"),
        ):
            owner._stage(tag="tag", manifest=big)
        self.assertIsNone(registry.transport("tag", "v1"))
        owner._stage(tag="tag", manifest=_manifest())  # a small one stages

    def test_a_failed_publication_shows_nothing(self):
        registry = DaemonRegistry()
        owner = CacheDaemonLoader(LoadConfig(), owner=True, registry=registry)
        owner._prepared_spec = SimpleNamespace(digest=lambda include_rank=True: "g")
        manifest = _manifest()

        def publish(self, *, exported, transport, group):
            self._stage(tag="tag", manifest=manifest)
            self._announce(tag="g", version="v1")
            # A later vote fails: the snapshot loader retracts and withdraws.
            self._retract(tag="g", version="v1")
            self._withdraw(tag="tag", manifest=manifest)
            raise RuntimeError("a peer failed")

        with (
            mock.patch.object(SnapshotLoader, "publish_snapshot", publish),
            self.assertRaisesRegex(RuntimeError, "a peer failed"),
        ):
            owner.publish_snapshot(exported=None, transport=None, group=None)
        self.assertIsNone(registry.find("tag", "g"))
        self.assertIsNone(registry.transport("tag", "v1"))

    def test_a_revoked_version_is_never_shown_again(self):
        registry = DaemonRegistry()
        registry.stage("tag", _manifest(), TorchIpcTransport())
        registry.show("group", "v1")
        registry.retract("group", "v1")
        with self.assertRaisesRegex(RuntimeError, "revoked"):
            registry.show("group", "v1")
        self.assertIsNone(registry.find("tag", "group"))
        self.assertIsNone(registry.transport("tag", "v1"))

    def test_a_daemon_publishes_into_a_registry(self):
        with self.assertRaises(ValueError):
            CacheDaemonLoader(LoadConfig(), owner=True)


if __name__ == "__main__":
    unittest.main()
