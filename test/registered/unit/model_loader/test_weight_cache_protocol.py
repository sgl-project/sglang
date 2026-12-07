"""
CPU-only unit tests for the weight cache protocol layer.

These cover the pure-Python logic that the GPU end-to-end test
(test_weight_cache_daemon.py) cannot exercise cheaply:

  - length-prefixed socket framing (send_msg/recv_msg) over socketpair()
  - protocol version checks before config or weight transfer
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
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest import mock

import torch

import sglang.srt.platforms as platforms_mod
from sglang.srt.platforms.device_mixin import DeviceMixin
from sglang.srt.platforms.xpu import XpuDeviceMixin
from sglang.srt.weight_cache.protocol import (
    CUDA_IPC_QUANT_SUPPORT,
    PROTOCOL_VERSION,
    XPU_VMM_QUANT_SUPPORT,
    CacheConfig,
    ProtocolVersionError,
    QuantIpcSupport,
    UnsupportedQuantForIPCError,
    check_ipc_quant_support,
    check_protocol_version,
    cleanup_stale_daemon_files,
    compute_env_stamp,
    get_ready_path,
    get_socket_path,
    handshake_with_daemon,
    hash_quant_config,
    is_ipc_quant_supported,
    recv_msg,
    send_msg,
)
from sglang.srt.weight_cache.transport import (
    TORCH_IPC_BACKEND,
    VMM_FD_BACKEND,
    TorchIpcTransportBackend,
    weight_cache_quant_hash,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

BLOCK_FP8 = {"weight_block_size": [128, 128]}


def _quant_platform(device_type, support):
    """Stand in for the active platform with one quantization-support table.

    The gate reads the table off ``current_platform``, so a runner's own device
    must not decide what these tests assert.
    """
    return mock.patch.object(
        platforms_mod,
        "current_platform",
        SimpleNamespace(
            device_type=device_type,
            weight_cache_quant_support=lambda: support,
        ),
        create=True,
    )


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
        moe_runner_backend="triton",
        quant_method="",
        quant_config_hash="",
        dtype="torch.float16",
        revision="",
        device_capability="8.0",
        torch_version="2.5.1",
        platform_env="",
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


class TestProtocolVersion(CustomTestCase):
    def _socket_pair(self):
        client, daemon = socket.socketpair()
        client.settimeout(5)
        daemon.settimeout(5)
        return client, daemon

    def test_requires_the_same_integer_version(self):
        check_protocol_version(PROTOCOL_VERSION)
        for version in (None, 0, PROTOCOL_VERSION + 1, "1", True, 1.0):
            with self.subTest(version=version):
                with self.assertRaises(ProtocolVersionError):
                    check_protocol_version(version)

    def test_client_rejects_an_unversioned_daemon(self):
        client, daemon = self._socket_pair()
        with client, daemon:
            # The old daemon replies to an unknown request, then closes.
            send_msg(
                daemon,
                {"status": "error", "message": "Unknown request type: handshake"},
            )
            with self.assertRaises(ProtocolVersionError):
                handshake_with_daemon(client)
            self.assertEqual(
                recv_msg(daemon),
                {"type": "handshake", "protocol_version": PROTOCOL_VERSION},
            )

    def test_client_checks_daemon_version_even_on_ok(self):
        for version in (None, 0, PROTOCOL_VERSION + 1, "1", True, 1.0):
            with self.subTest(version=version):
                client, daemon = self._socket_pair()
                with client, daemon:
                    send_msg(daemon, {"status": "ok", "protocol_version": version})
                    with self.assertRaises(ProtocolVersionError):
                        handshake_with_daemon(client)

    def test_client_does_not_accept_a_failed_handshake(self):
        client, daemon = self._socket_pair()
        with client, daemon:
            send_msg(
                daemon,
                {
                    "status": "error",
                    "protocol_version": PROTOCOL_VERSION,
                    "message": "Daemon is not ready",
                },
            )
            with self.assertRaises(RuntimeError):
                handshake_with_daemon(client)


class TestDaemonProtocolVersion(CustomTestCase):
    def setUp(self):
        super().setUp()
        from sglang.srt.weight_cache.daemon import WeightCacheDaemon

        # Test the real socket handler without model or GPU setup.
        self.daemon = WeightCacheDaemon.__new__(WeightCacheDaemon)
        self.daemon.gpu_id = 0
        self.daemon.config = _make_cache_config()
        self.daemon.state_entries = {}
        self.daemon.preloaded_weights_bytes = 0
        backend = TorchIpcTransportBackend()
        self.daemon.transport_backend = SimpleNamespace(
            name=backend.name,
            send_fetch_state_response=mock.Mock(
                side_effect=backend.send_fetch_state_response
            ),
        )

    def _exchange(self, request):
        client, server = socket.socketpair()
        with client, server:
            client.settimeout(5)
            server.settimeout(5)
            send_msg(client, request)
            self.daemon._handle_connection(server)
            return recv_msg(client)

    def _fetch_after_handshake(self, version):
        client, server = socket.socketpair()
        with client, server, ThreadPoolExecutor(max_workers=1) as executor:
            client.settimeout(5)
            server.settimeout(5)
            handler = executor.submit(self.daemon._handle_connection, server)
            self.assertEqual(
                handshake_with_daemon(client), self.daemon.transport_backend.name
            )
            send_msg(
                client,
                {
                    "type": "fetch_state",
                    "protocol_version": version,
                    "config": self.daemon.config.to_dict(),
                },
            )
            response = recv_msg(client)
            handler.result(timeout=5)
            return response

    def test_matching_handshake_and_fetch_share_one_connection(self):
        response = self._fetch_after_handshake(PROTOCOL_VERSION)
        self.assertEqual(response["status"], "ok")
        self.assertEqual(response["config"], self.daemon.config.to_dict())
        self.assertEqual(response["entries"], {})
        self.daemon.transport_backend.send_fetch_state_response.assert_called_once()

    def test_rocm_bf16_moe_mismatch_precedes_weight_transfer(self):
        from sglang.srt.layers.moe import MoeRunnerBackend
        from sglang.srt.layers.quantization import unquant
        from sglang.srt.platforms import current_platform

        def config_for(runner, use_aiter, deterministic=False):
            with mock.patch.multiple(
                unquant, _use_aiter=use_aiter, _skip_aiter_unquant=deterministic
            ):
                return _make_cache_config(
                    dtype="torch.bfloat16",
                    moe_runner_backend=runner.value,
                    quant_config_hash=weight_cache_quant_hash(
                        "",
                        None,
                        transport=VMM_FD_BACKEND,
                        moe_runner_backend=runner.value,
                    ),
                )

        with mock.patch.object(current_platform, "is_rocm", return_value=True):
            aiter_auto = config_for(MoeRunnerBackend.AUTO, True)
            triton_auto = config_for(MoeRunnerBackend.AUTO, False)
            self.assertEqual(
                triton_auto, config_for(MoeRunnerBackend.AUTO, True, deterministic=True)
            )
            for daemon_config, engine_config in (
                (aiter_auto, triton_auto),
                (
                    config_for(MoeRunnerBackend.AITER, True),
                    config_for(MoeRunnerBackend.TRITON, True),
                ),
            ):
                with self.subTest(runner=daemon_config.moe_runner_backend):
                    self.daemon.config = daemon_config
                    response = self._exchange(
                        {
                            "type": "fetch_state",
                            "protocol_version": PROTOCOL_VERSION,
                            "config": engine_config.to_dict(),
                        }
                    )
                    self.assertNotEqual(
                        daemon_config.quant_config_hash, engine_config.quant_config_hash
                    )
                    self.assertEqual(response["status"], "mismatch")
            self.daemon.transport_backend.send_fetch_state_response.assert_not_called()

    def test_rocm_dense_fingerprint_ignores_unset_moe_flags(self):
        """The scheduler sets MoE flags only for MoE models, so a dense engine's
        flags can differ from its daemon's; the fingerprints must still match."""
        from sglang.srt.layers.moe import MoeRunnerBackend
        from sglang.srt.layers.quantization import unquant
        from sglang.srt.platforms import current_platform

        hashes = set()
        for runtime_flag in (MoeRunnerBackend.AUTO, MoeRunnerBackend.TRITON):
            with (
                mock.patch.object(current_platform, "is_rocm", return_value=True),
                mock.patch.multiple(
                    unquant,
                    _use_aiter=True,
                    _skip_aiter_unquant=False,
                    get_moe_runner_backend=mock.Mock(return_value=runtime_flag),
                ),
            ):
                hashes.add(
                    weight_cache_quant_hash(
                        "", None, transport=VMM_FD_BACKEND, moe_runner_backend="triton"
                    )
                )
        self.assertEqual(len(hashes), 1)

    def _loader_fetch(self, handle_request=None, error=None):
        from sglang.srt.configs.load_config import LoadConfig, LoadFormat
        from sglang.srt.weight_cache import ipc_loader

        config = self.daemon.config
        model_config = SimpleNamespace(
            model_path=config.model_path,
            hf_config=SimpleNamespace(
                architectures=[config.model_arch], quantization_config=None
            ),
            quantization=None,
            revision=None,
            dtype=config.dtype,
        )
        parallel = SimpleNamespace(**config.to_dict(), moe_ep_size=config.ep_size)
        execution = SimpleNamespace(
            moe=SimpleNamespace(
                moe_a2a_backend=config.moe_a2a_backend,
                moe_runner_backend=config.moe_runner_backend,
            )
        )
        env_stamp = {
            "device_capability": config.device_capability,
            "torch_version": config.torch_version,
        }
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener,
        ):
            socket_path = os.path.join(tmpdir, "daemon.sock")
            listener.settimeout(5)
            listener.bind(socket_path)
            listener.listen(1)

            def serve_client():
                conn, _ = listener.accept()
                with conn:
                    conn.settimeout(5)
                    (handle_request or self.daemon._handle_connection)(conn)

            loader = ipc_loader.WeightCacheModelLoader(
                load_config=LoadConfig(load_format=LoadFormat.IPC_CACHE),
                socket_path=socket_path,
            )
            with (
                ThreadPoolExecutor(max_workers=1) as executor,
                mock.patch.multiple(
                    ipc_loader,
                    get_parallel=mock.Mock(return_value=parallel),
                    get_exec=mock.Mock(return_value=execution),
                    compute_env_stamp=mock.Mock(return_value=env_stamp),
                ),
            ):
                daemon = executor.submit(serve_client)
                if error is None:
                    response = loader._fetch_from_cache(
                        model_config, device_config=None
                    )
                else:
                    with self.assertRaisesRegex(RuntimeError, error):
                        loader._fetch_from_cache(model_config, device_config=None)
                    response = None
                daemon.result(timeout=5)
        return response

    def test_loader_fetches_from_the_daemon(self):
        response = self._loader_fetch()
        self.assertEqual(response["config"], self.daemon.config.to_dict())
        self.assertEqual(response["transport_backend"], TORCH_IPC_BACKEND)
        self.daemon.transport_backend.send_fetch_state_response.assert_called_once()

    def test_loader_negotiates_hip_vmm_weight_fingerprint_before_mapping(self):
        from sglang.srt.layers.quantization import unquant
        from sglang.srt.weight_cache import ipc_loader

        for rocm, announced, served, error in (
            (True, VMM_FD_BACKEND, VMM_FD_BACKEND, None),
            (True, None, VMM_FD_BACKEND, "requires a daemon that advertises"),
            (True, TORCH_IPC_BACKEND, VMM_FD_BACKEND, "announced.*but served"),
            (True, None, TORCH_IPC_BACKEND, None),
            (False, None, VMM_FD_BACKEND, None),
        ):
            with self.subTest(rocm=rocm, announced=announced, served=served):
                backend = mock.Mock()
                backend.recv_fetch_state_response.side_effect = lambda sock, result: (
                    result
                )
                with (
                    mock.patch.object(
                        ipc_loader.current_platform, "is_rocm", return_value=rocm
                    ),
                    mock.patch.object(unquant, "_use_aiter", False),
                    mock.patch.object(
                        ipc_loader, "get_client_transport_backend", return_value=backend
                    ) as choose_backend,
                    mock.patch.object(ipc_loader, "check_hip_vmm_support"),
                ):
                    expected_hash = hash_quant_config(None)
                    if rocm and announced == VMM_FD_BACKEND:
                        expected_hash = weight_cache_quant_hash(
                            "",
                            None,
                            transport=VMM_FD_BACKEND,
                            moe_runner_backend=self.daemon.config.moe_runner_backend,
                        )
                        self.assertNotEqual(expected_hash, hash_quant_config(None))

                    def handle_request(conn):
                        handshake = recv_msg(conn)
                        self.assertEqual(handshake["type"], "handshake")
                        reply = {"status": "ok", "protocol_version": PROTOCOL_VERSION}
                        if announced is not None:
                            reply["transport_backend"] = announced
                        send_msg(conn, reply)
                        fetch = recv_msg(conn)
                        self.assertEqual(
                            fetch["config"]["quant_config_hash"], expected_hash
                        )
                        send_msg(conn, {"status": "ok", "transport_backend": served})

                    response = self._loader_fetch(handle_request, error)
                    if error is None:
                        self.assertEqual(response["transport_backend"], served)
                        self.assertEqual(
                            choose_backend.call_args_list,
                            [mock.call(TORCH_IPC_BACKEND), mock.call(served)],
                        )
                        backend.recv_fetch_state_response.assert_called_once()
                    else:
                        choose_backend.assert_called_once_with(TORCH_IPC_BACKEND)
                        backend.recv_fetch_state_response.assert_not_called()

    def test_invalid_client_version_is_rejected_before_config_parse(self):
        for request_type in ("handshake", "fetch_state"):
            for version in (None, 0, PROTOCOL_VERSION + 1, "1", True, 1.0):
                with self.subTest(request_type=request_type, version=version):
                    # No config: a version check after config access would fail.
                    request = {"type": request_type}
                    if version is not None:
                        request["protocol_version"] = version
                    response = self._exchange(request)
                    self.assertEqual(response["status"], "protocol_mismatch")
                    self.assertEqual(response["protocol_version"], PROTOCOL_VERSION)
        self.daemon.transport_backend.send_fetch_state_response.assert_not_called()

    def test_fetch_cannot_change_version_after_handshake(self):
        response = self._fetch_after_handshake(PROTOCOL_VERSION + 1)
        self.assertEqual(response["status"], "protocol_mismatch")
        self.daemon.transport_backend.send_fetch_state_response.assert_not_called()

    def test_health_requests_still_work_after_a_rejected_client(self):
        self.assertEqual(
            self._exchange({"type": "fetch_state"})["status"], "protocol_mismatch"
        )
        self.assertEqual(self._exchange({"type": "ping"})["status"], "ok")
        response = self._exchange({"type": "query_config"})
        self.assertEqual(response["status"], "ok")
        self.assertEqual(response["config"], self.daemon.config.to_dict())
        self.daemon.transport_backend.send_fetch_state_response.assert_not_called()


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
            ("moe_runner_backend", "flashinfer_trtllm_routed"),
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


class TestIpcQuantAllowlistCudaAlike(CustomTestCase):
    """The CUDA-alike decisions, which must not change: every platform that does
    not override the hook reaches this table through the DeviceMixin default."""

    def setUp(self):
        self.platform = _quant_platform("cuda", CUDA_IPC_QUANT_SUPPORT)
        self.platform.start()
        self.addCleanup(self.platform.stop)

    def test_unquantized_is_supported_dense_and_moe(self):
        self.assertTrue(is_ipc_quant_supported("", None, is_moe=False))
        self.assertTrue(is_ipc_quant_supported("", None, is_moe=True))

    def test_block_fp8_supported_but_per_tensor_fp8_rejected(self):
        self.assertTrue(is_ipc_quant_supported("fp8", BLOCK_FP8, is_moe=False))
        self.assertTrue(is_ipc_quant_supported("fp8", BLOCK_FP8, is_moe=True))
        # Per-tensor FP8 (no weight_block_size) transposes the weight during
        # post-processing -> not reproducible by the meta-init client.
        self.assertFalse(is_ipc_quant_supported("fp8", {}, is_moe=False))
        self.assertFalse(is_ipc_quant_supported("fp8", None, is_moe=False))

    def test_unknown_method_rejected(self):
        self.assertFalse(is_ipc_quant_supported("gptq_marlin", None, is_moe=False))
        self.assertFalse(is_ipc_quant_supported("awq", None, is_moe=False))

    def test_check_raises_on_unsupported(self):
        with self.assertRaises(UnsupportedQuantForIPCError):
            check_ipc_quant_support("awq", None, where="client", is_moe=False)
        # Per-tensor FP8 must also raise even though "fp8" is a known key.
        with self.assertRaises(UnsupportedQuantForIPCError):
            check_ipc_quant_support("fp8", {}, where="daemon", is_moe=False)

    def test_check_passes_on_supported(self):
        # Should not raise.
        check_ipc_quant_support("", None, where="daemon", is_moe=False)
        check_ipc_quant_support("", None, where="daemon", is_moe=True)
        check_ipc_quant_support("fp8", BLOCK_FP8, where="daemon", is_moe=True)


class TestIpcQuantAllowlistXpu(CustomTestCase):
    """XPU allows only unquantized dense weights."""

    def setUp(self):
        self.platform = _quant_platform("xpu", XPU_VMM_QUANT_SUPPORT)
        self.platform.start()
        self.addCleanup(self.platform.stop)

    def test_unquantized_dense_is_supported(self):
        self.assertTrue(is_ipc_quant_supported("", None, is_moe=False))
        check_ipc_quant_support("", None, where="daemon", is_moe=False)

    def test_unquantized_moe_fails_closed(self):
        # Dense parity says nothing about MoE expert weights, which take their
        # own create_weights branch; no real MoE checkpoint has been compared.
        self.assertFalse(is_ipc_quant_supported("", None, is_moe=True))
        for where in ("daemon", "client"):
            with self.assertRaises(UnsupportedQuantForIPCError) as caught:
                check_ipc_quant_support("", None, where=where, is_moe=True)
            self.assertIn("not for a MoE model", str(caught.exception))

    def test_every_quantized_method_fails_closed(self):
        # Block FP8 included, which CUDA has verified: a method is verified per
        # platform, and nothing establishes that the XPU vmm_fd manifest carries
        # what an XPU FP8 post-process leaves behind.
        for method, config in (
            ("fp8", BLOCK_FP8),
            ("fp8", {}),
            ("mxfp4", None),
            ("w8a8_int8", None),
            ("awq", None),
            ("gptq_marlin", None),
            ("compressed-tensors", None),
        ):
            for is_moe in (False, True):
                with self.subTest(method=method, is_moe=is_moe):
                    self.assertFalse(
                        is_ipc_quant_supported(method, config, is_moe=is_moe)
                    )
                    with self.assertRaises(UnsupportedQuantForIPCError):
                        check_ipc_quant_support(
                            method, config, where="daemon", is_moe=is_moe
                        )

    def test_error_names_the_platform_and_the_model_shape(self):
        with self.assertRaises(UnsupportedQuantForIPCError) as caught:
            check_ipc_quant_support("awq", None, where="client", is_moe=True)
        message = str(caught.exception)
        self.assertIn("'xpu'", message)
        self.assertIn("MoE", message)
        self.assertIn("'awq'", message)


class TestIpcQuantAllowlistPlatformIsolation(CustomTestCase):
    """A method verified on one device must not become enabled on another."""

    def test_cuda_verification_does_not_enable_xpu(self):
        with _quant_platform("cuda", CUDA_IPC_QUANT_SUPPORT):
            self.assertTrue(is_ipc_quant_supported("fp8", BLOCK_FP8, is_moe=False))
        with _quant_platform("xpu", XPU_VMM_QUANT_SUPPORT):
            self.assertFalse(is_ipc_quant_supported("fp8", BLOCK_FP8, is_moe=False))

    def test_xpu_entries_cannot_widen_what_a_cuda_alike_device_serves(self):
        # Every XPU entry is also a CUDA-alike entry, and no narrower there, so
        # adding to the XPU table can never enable something on another device.
        for method, support in XPU_VMM_QUANT_SUPPORT.items():
            with self.subTest(method=method):
                self.assertIn(method, CUDA_IPC_QUANT_SUPPORT)
                cuda = CUDA_IPC_QUANT_SUPPORT[method]
                self.assertTrue(cuda.dense or not support.dense)
                self.assertTrue(cuda.moe or not support.moe)

    def test_real_platform_classes_hand_out_the_expected_tables(self):
        # Called off the class: neither override reads self, and instantiating a
        # platform would need its device present on the runner.
        self.assertIs(
            DeviceMixin.weight_cache_quant_support(None), CUDA_IPC_QUANT_SUPPORT
        )
        self.assertIs(
            XpuDeviceMixin.weight_cache_quant_support(None), XPU_VMM_QUANT_SUPPORT
        )

    def test_xpu_allows_nothing_quantized_at_all(self):
        self.assertEqual(set(XPU_VMM_QUANT_SUPPORT), {""})


class TestQuantIpcSupportShapeGating(CustomTestCase):
    """Dense and MoE gate independently, and an absent entry fails closed."""

    def test_dense_only_entry_refuses_moe(self):
        table = {"": QuantIpcSupport(dense=True, moe=False)}
        with _quant_platform("xpu", table):
            self.assertTrue(is_ipc_quant_supported("", None, is_moe=False))
            self.assertFalse(is_ipc_quant_supported("", None, is_moe=True))
            with self.assertRaises(UnsupportedQuantForIPCError) as caught:
                check_ipc_quant_support("", None, where="daemon", is_moe=True)
            self.assertIn("not for a MoE model", str(caught.exception))

    def test_moe_only_entry_refuses_dense(self):
        table = {"": QuantIpcSupport(dense=False, moe=True)}
        with _quant_platform("xpu", table):
            self.assertFalse(is_ipc_quant_supported("", None, is_moe=False))
            self.assertTrue(is_ipc_quant_supported("", None, is_moe=True))

    def test_empty_table_refuses_everything(self):
        with _quant_platform("npu", {}):
            self.assertFalse(is_ipc_quant_supported("", None, is_moe=False))
            with self.assertRaises(UnsupportedQuantForIPCError):
                check_ipc_quant_support("", None, where="daemon", is_moe=False)

    def test_requires_predicate_runs_after_the_shape_gate(self):
        calls = []

        def requires(config):
            calls.append(config)
            return True

        table = {"fp8": QuantIpcSupport(dense=True, moe=False, requires=requires)}
        with _quant_platform("cuda", table):
            self.assertFalse(is_ipc_quant_supported("fp8", BLOCK_FP8, is_moe=True))
            self.assertEqual(calls, [])
            self.assertTrue(is_ipc_quant_supported("fp8", BLOCK_FP8, is_moe=False))
            self.assertEqual(calls, [BLOCK_FP8])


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


class TestLoaderProtocolVersion(CustomTestCase):
    def _model_config(self):

        # Minimal stand-in: the loader reads hf_config.quantization_config,
        # quantization, and hf_config.architectures plus hf_text_config, which
        # the quantization gate walks to tell a dense checkpoint from an MoE one.
        hf_config = SimpleNamespace(
            architectures=["LlamaForCausalLM"], quantization_config=None
        )
        return SimpleNamespace(
            model_path="/models/demo",
            hf_config=hf_config,
            hf_text_config=hf_config,
            quantization=None,
            revision=None,
            dtype="torch.float16",
        )

    def test_old_daemon_does_not_trigger_a_disk_fallback(self):
        from sglang.srt.configs.load_config import LoadConfig, LoadFormat
        from sglang.srt.weight_cache.ipc_loader import WeightCacheModelLoader

        def reply_as_old_daemon(listener):
            conn, _ = listener.accept()
            with conn:
                conn.settimeout(5)
                self.assertEqual(recv_msg(conn)["type"], "handshake")
                send_msg(
                    conn,
                    {"status": "error", "message": "Unknown request type: handshake"},
                )

        for mode in ("client", "daemon"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmpdir:
                socket_path = os.path.join(tmpdir, "daemon.sock")
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
                    listener.settimeout(5)
                    listener.bind(socket_path)
                    listener.listen(1)
                    loader = WeightCacheModelLoader(
                        load_config=LoadConfig(load_format=LoadFormat.IPC_CACHE),
                        socket_path=socket_path,
                        weight_cache_mode=mode,
                    )
                    with (
                        ThreadPoolExecutor(max_workers=1) as executor,
                        mock.patch.object(loader, "_fallback_load") as fallback,
                        mock.patch(
                            "sglang.srt.weight_cache.ipc_loader.get_parallel"
                        ) as get_parallel,
                    ):
                        daemon = executor.submit(reply_as_old_daemon, listener)
                        with self.assertRaises(ProtocolVersionError):
                            loader.load_model(
                                model_config=self._model_config(), device_config=None
                            )
                        daemon.result(timeout=5)
                    fallback.assert_not_called()
                    get_parallel.assert_not_called()


class TestEnvStampPlatformContribution(CustomTestCase):
    @staticmethod
    def _platform(stamp):
        return mock.patch.object(
            platforms_mod,
            "current_platform",
            SimpleNamespace(
                get_device_capability=lambda: None,
                weight_cache_env_stamp=lambda: stamp,
            ),
            create=True,
        )

    def test_contribution_is_sorted_so_dict_order_cannot_change_it(self):
        with self._platform({"b": "2", "a": "1"}):
            first = compute_env_stamp()["platform_env"]
        with self._platform({"a": "1", "b": "2"}):
            second = compute_env_stamp()["platform_env"]
        self.assertEqual(first, "a=1,b=2")
        self.assertEqual(first, second)

    def test_platform_with_no_extra_identity_leaves_the_field_empty(self):
        with self._platform({}):
            stamp = compute_env_stamp()
        self.assertEqual(stamp["platform_env"], "")
        self.assertEqual(
            set(stamp), {"device_capability", "torch_version", "platform_env"}
        )

    def test_identity_failure_is_not_swallowed(self):
        def boom():
            raise RuntimeError("incomplete XPU environment stamp")

        with mock.patch.object(
            platforms_mod,
            "current_platform",
            SimpleNamespace(
                get_device_capability=lambda: None, weight_cache_env_stamp=boom
            ),
            create=True,
        ):
            with self.assertRaises(RuntimeError):
                compute_env_stamp()

    def test_differing_platform_identity_breaks_compatibility(self):
        base = (
            "sgl_kernel_xpu_version=0.5.0,xpu_architecture=21479031808,"
            "xpu_driver_version=1.15.39122+11"
        )
        daemon = _make_cache_config(platform_env=base)
        for label, other in (
            ("architecture", base.replace("21479031808", "11476656128")),
            ("driver", base.replace("1.15.39122+11", "1.14.38000+5")),
            ("kernel", base.replace("0.5.0", "0.6.0")),
            ("absent", ""),
        ):
            with self.subTest(differs=label):
                self.assertFalse(daemon.matches(_make_cache_config(platform_env=other)))
        self.assertTrue(daemon.matches(_make_cache_config(platform_env=base)))

    def test_peer_predating_the_field_mismatches_rather_than_crashing(self):
        config = _make_cache_config(platform_env="xpu_architecture=21479031808")
        legacy = config.to_dict()
        legacy.pop("platform_env")
        decoded = CacheConfig.from_dict(legacy)
        self.assertEqual(decoded.platform_env, "")
        self.assertFalse(config.matches(decoded))


if __name__ == "__main__":
    unittest.main()
