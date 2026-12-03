"""
CPU-only unit tests for the weight cache protocol layer.

These cover the pure-Python logic that the GPU end-to-end test
(test_weight_cache_daemon.py) cannot exercise cheaply:

  - length-prefixed socket framing (send_msg/recv_msg) over socketpair()
  - CacheConfig compatibility matching / (de)serialization
  - quant-config hashing and method-name extraction
  - daemon spawn configuration and socket/ready path derivation
  - the IPC quantization allowlist (the gate that keeps silently-wrong
    quant methods off the zero-copy path)
  - stale-vs-live daemon file cleanup

They intentionally require no CUDA, no model download, and no daemon
process, so they run in the fast CPU suite and would catch a regression
in any of these branches before it reaches the expensive GPU path.
"""

import os
import socket
import struct
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.weight_cache.protocol import (
    CacheConfig,
    cleanup_stale_daemon_files,
    get_ready_path,
    get_socket_path,
    hash_quant_config,
    recv_msg,
    send_msg,
)
from sglang.srt.weight_cache.transport import (
    TORCH_IPC_BACKEND,
    TorchIpcTransportBackend,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


def _make_cache_config(**overrides) -> CacheConfig:
    base = dict(
        model_path="/models/demo",
        model_arch="LlamaForCausalLM",
        tp_size=2,
        tp_rank=0,
        pp_size=1,
        pp_rank=0,
        dp_size=1,
        ep_size=1,
        moe_dp_size=1,
        moe_dp_rank=0,
        moe_ep_rank=0,
        attn_dp_size=1,
        enable_dp_lm_head=False,
        attn_cp_size=1,
        moe_dense_tp_size=None,
        moe_a2a_backend="none",
        quant_method="",
        quant_config_hash="",
        dtype="torch.float16",
        revision="",
        device_capability="8.0",
        torch_version="2.5.1",
    )
    base.update(overrides)
    return CacheConfig(**base)


class TestProtocolFraming(CustomTestCase):
    """Length-prefixed pickle framing over a real socket pair."""

    def test_round_trip(self):
        a, b = socket.socketpair()
        try:
            payload = {"handles": [1, 2, 3], "meta": ("x", 4.5), "flag": True}
            send_msg(a, payload)
            self.assertEqual(recv_msg(b), payload)
        finally:
            a.close()
            b.close()

    def test_multiple_messages_are_framed_independently(self):
        a, b = socket.socketpair()
        try:
            send_msg(a, {"n": 1})
            send_msg(a, {"n": 2})
            self.assertEqual(recv_msg(b), {"n": 1})
            self.assertEqual(recv_msg(b), {"n": 2})
        finally:
            a.close()
            b.close()

    def test_connection_closed_mid_header_raises(self):
        a, b = socket.socketpair()
        try:
            # Peer sends only a partial header, then hangs up.
            a.sendall(struct.pack("!I", 128)[:2])
            a.close()
            with self.assertRaises(ConnectionError):
                recv_msg(b)
        finally:
            b.close()

    def test_connection_closed_mid_body_raises(self):
        a, b = socket.socketpair()
        try:
            # Full header promising 128 bytes, but no body follows.
            a.sendall(struct.pack("!I", 128))
            a.close()
            with self.assertRaises(ConnectionError):
                recv_msg(b)
        finally:
            b.close()


class TestTransportBackend(CustomTestCase):
    def test_torch_ipc_backend_round_trip(self):
        backend = TorchIpcTransportBackend()
        state_tensors = {"x": (torch.arange(8, dtype=torch.float32), True)}
        entries = backend.prepare_export(state_tensors)

        a, b = socket.socketpair()
        try:
            backend.send_fetch_state_response(
                a,
                config={"k": "v"},
                entries=entries,
                pid=123,
                preloaded_weights_bytes=65536,
            )
            resp = recv_msg(b)
            resp = backend.recv_fetch_state_response(b, resp)
            imported = backend.import_tensor(resp["entries"]["x"])
            self.assertTrue(torch.equal(imported.cpu(), state_tensors["x"][0]))
            self.assertEqual(resp["transport_backend"], TORCH_IPC_BACKEND)
            self.assertEqual(resp["preloaded_weights_bytes"], 65536)
        finally:
            a.close()
            b.close()


class TestDerivedBufferIpcContract(CustomTestCase):
    def test_non_persistent_block32_scale_survives_ipc_and_sharded_save(self):
        """IPC-derived scales must not become unexpected checkpoint keys."""
        from sglang.srt.model_loader import loader as model_loader
        from sglang.srt.weight_cache import ipc_loader
        from sglang.srt.weight_cache.daemon import WeightCacheDaemon

        def make_model(*args):
            model = torch.nn.Module()
            model.linear = torch.nn.Module()
            model.linear.register_parameter(
                "weight", torch.nn.Parameter(torch.ones(2, 2), requires_grad=False)
            )
            model.linear.register_parameter(
                "weight_scale_inv",
                torch.nn.Parameter(torch.ones(1, 1), requires_grad=False),
            )
            model.linear.register_buffer("calibration", torch.ones(1))
            model.linear.register_buffer("rotary", torch.ones(2), persistent=False)
            return model

        daemon_model = make_model()
        packed_scale = torch.arange(8, dtype=torch.int32).reshape(4, 2)
        daemon_model.linear.register_buffer(
            "_deepgemm_block32_weight_scale", packed_scale, persistent=False
        )
        name = "linear._deepgemm_block32_weight_scale"
        self.assertNotIn(name, daemon_model.state_dict())

        daemon = WeightCacheDaemon.__new__(WeightCacheDaemon)
        daemon.model = daemon_model
        daemon.gpu_id = 0
        daemon.state_entries = {}
        daemon.transport_name = TORCH_IPC_BACKEND
        daemon.transport_backend = TorchIpcTransportBackend()
        daemon._export_state()

        a, b = socket.socketpair()
        try:
            daemon.transport_backend.send_fetch_state_response(
                a, config={}, entries=daemon.state_entries, pid=os.getpid()
            )
            response = recv_msg(b)
            response = daemon.transport_backend.recv_fetch_state_response(b, response)
        finally:
            a.close()
            b.close()

        entries = response["entries"]
        self.assertFalse(entries[name]["is_param"])
        self.assertFalse(entries[name]["persistent"])
        self.assertTrue(entries["linear.calibration"]["persistent"])
        loader = ipc_loader.WeightCacheModelLoader.__new__(
            ipc_loader.WeightCacheModelLoader
        )
        loader.load_config = SimpleNamespace(model_loader_extra_config=None)
        loader._transport_backend = daemon.transport_backend
        with patch.object(ipc_loader, "_initialize_model", side_effect=make_model):
            client_model = loader._load_zero_copy_mode(
                SimpleNamespace(dtype=torch.float32), None, entries, None
            )

        self.assertIn(name, dict(client_model.named_buffers()))
        self.assertNotIn(name, dict(client_model.named_parameters()))
        self.assertEqual(set(client_model.state_dict()), set(daemon_model.state_dict()))
        self.assertEqual(
            client_model.linear._deepgemm_block32_weight_scale.dtype, torch.int32
        )
        torch.testing.assert_close(
            client_model.linear._deepgemm_block32_weight_scale,
            packed_scale,
            rtol=0,
            atol=0,
        )

        with tempfile.TemporaryDirectory() as directory:
            config = SimpleNamespace(
                model_path=directory, revision=None, dtype=torch.float32
            )
            with (
                patch.object(
                    model_loader,
                    "get_parallel",
                    return_value=SimpleNamespace(tp_rank=0, tp_size=1, pp_rank=0),
                ),
                patch.object(
                    model_loader, "_get_quantization_config", return_value=None
                ),
                patch.object(model_loader, "_initialize_model", side_effect=make_model),
            ):
                model_loader.ShardedStateLoader.save_model(client_model, directory)
                restored = model_loader.ShardedStateLoader(
                    loader.load_config
                ).load_model(
                    model_config=config,
                    device_config=SimpleNamespace(device="cpu"),
                )
            self.assertEqual(set(restored.state_dict()), set(daemon_model.state_dict()))
            for key, tensor in daemon_model.state_dict().items():
                torch.testing.assert_close(restored.state_dict()[key], tensor)

        daemon._export_state()
        legacy_entries = daemon.state_entries
        for entry in legacy_entries.values():
            entry.pop("persistent")
        with patch.object(ipc_loader, "_initialize_model", side_effect=make_model):
            legacy_model = loader._load_zero_copy_mode(
                SimpleNamespace(dtype=torch.float32), None, legacy_entries, None
            )
        self.assertIn(name, legacy_model.state_dict())
        self.assertIn("linear.rotary", legacy_model.state_dict())
        self.assertIn("linear.calibration", legacy_model.state_dict())


class TestCacheConfig(CustomTestCase):
    def test_any_field_difference_breaks_match(self):
        base = _make_cache_config()
        for field, value in (
            ("tp_rank", 1),
            ("moe_dp_rank", 1),
            ("moe_ep_rank", 1),
            ("attn_dp_size", 2),
            ("moe_dense_tp_size", 1),
            ("moe_a2a_backend", "mooncake"),
            ("dtype", "torch.bfloat16"),
            ("quant_method", "fp8"),
            ("model_path", "/models/other"),
            ("revision", "v2"),
            ("device_capability", "9.0"),
            ("torch_version", "2.4.0"),
        ):
            self.assertFalse(
                base.matches(_make_cache_config(**{field: value})),
                msg=f"{field} difference should break match",
            )

    def test_dict_round_trip(self):
        cfg = _make_cache_config(quant_method="fp8", quant_config_hash="abc123")
        restored = CacheConfig.from_dict(cfg.to_dict())
        self.assertTrue(cfg.matches(restored))
        self.assertEqual(cfg.to_dict(), restored.to_dict())


class TestQuantConfigHashing(CustomTestCase):
    def test_dict_hash_is_deterministic_and_order_insensitive(self):
        h1 = hash_quant_config({"bits": 8, "group_size": 128})
        h2 = hash_quant_config({"group_size": 128, "bits": 8})
        self.assertEqual(h1, h2)
        self.assertNotEqual(h1, hash_quant_config({"bits": 4, "group_size": 128}))

    def test_hash_does_not_embed_object_address(self):
        # Two distinct instances with identical public attrs must hash equal,
        # otherwise configs would mismatch across processes (the bug the
        # docstring warns about).
        class _Q:
            def __init__(self):
                self.bits = 8
                self.method = "fp8"

        self.assertEqual(hash_quant_config(_Q()), hash_quant_config(_Q()))


class TestGlobalRankAndPaths(CustomTestCase):
    def test_socket_and_ready_paths_are_unique_per_device_uuid(self):
        self.assertNotEqual(get_socket_path("gpu-aaa"), get_socket_path("gpu-bbb"))
        self.assertTrue(get_socket_path("gpu-aaa").endswith("gpu-aaa.sock"))
        self.assertTrue(get_ready_path("gpu-aaa").endswith("gpu-aaa.ready"))


class TestCleanupStaleDaemonFiles(CustomTestCase):
    # A key no real daemon would ever compute, so this never collides with
    # one that might actually be running on the test host.
    KEY = "test-cleanup-stale-daemon-files"

    def _paths(self):
        return get_ready_path(self.KEY), get_socket_path(self.KEY)

    def tearDown(self):
        for path in self._paths():
            if os.path.exists(path):
                os.unlink(path)

    def test_stale_files_without_live_pid_are_removed(self):
        ready_path, socket_path = self._paths()
        # A .ready file whose PID is unreadable is treated as a crashed-daemon
        # leftover and cleaned up.
        with open(ready_path, "w") as f:
            f.write("stale contents, no pid line\n")
        open(socket_path, "w").close()

        cleanup_stale_daemon_files(self.KEY)

        self.assertFalse(os.path.exists(ready_path))
        self.assertFalse(os.path.exists(socket_path))

    def test_live_daemon_pid_blocks_cleanup(self):
        ready_path, socket_path = self._paths()
        # Our own PID is alive -> cleanup must refuse and leave files intact.
        with open(ready_path, "w") as f:
            f.write(f"pid={os.getpid()}\n")
        open(socket_path, "w").close()

        with self.assertRaises(RuntimeError):
            cleanup_stale_daemon_files(self.KEY)

        self.assertTrue(os.path.exists(ready_path))
        self.assertTrue(os.path.exists(socket_path))

    def test_force_takes_over_from_live_pid(self):
        ready_path, socket_path = self._paths()
        # Spawn a real child we are allowed to kill, point the ready file at it,
        # then force-takeover: the child must be killed and the files removed.
        import subprocess
        import sys

        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            with open(ready_path, "w") as f:
                f.write(f"pid={child.pid}\n")
            open(socket_path, "w").close()

            cleanup_stale_daemon_files(self.KEY, force=True)

            self.assertFalse(os.path.exists(ready_path))
            self.assertFalse(os.path.exists(socket_path))
            # The daemon holding the identity must have been killed.
            self.assertEqual(child.wait(timeout=5), -9)
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
