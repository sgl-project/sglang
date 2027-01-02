"""
CPU-only unit tests for the weight cache protocol layer.

These cover the pure-Python logic that the GPU end-to-end test
(test_weight_cache_daemon.py) cannot exercise cheaply:

  - length-prefixed socket framing (send_msg/recv_msg) over socketpair()
  - protocol version checks before config or weight transfer
  - LoadSpec: its sections, builder, digests and schema validation
  - the LoadSpec comparison between a daemon and its engines
  - quant-config hashing
  - socket and ready path derivation
  - stale-vs-live daemon file cleanup

They intentionally require no CUDA, no model download, and no daemon
process, so they run in the fast CPU suite and would catch a regression
in any of these branches before it reaches the expensive GPU path.
"""

import contextlib
import copy
import gc
import json
import os
import pickle
import socket
import struct
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import msgspec
import torch
from safetensors.torch import save_file
from transformers import LlamaConfig, PretrainedConfig

from sglang.srt.configs.load_config import LoadConfig, LoadFormat
from sglang.srt.layers.moe.utils import get_moe_runner_backend
from sglang.srt.model_loader.loader import DefaultModelLoader, get_model_loader
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.weight_cache.config import build_load_spec, path_checkpoint_id
from sglang.srt.weight_cache.daemon import WeightCacheDaemon
from sglang.srt.weight_cache.legacy_ipc import LegacyIpcReader
from sglang.srt.weight_cache.protocol import (
    PROTOCOL_VERSION,
    ProtocolVersionError,
    check_protocol_version,
    get_ready_path,
    get_socket_path,
    handshake_with_daemon,
    hash_quant_config,
    load_spec_mismatches,
    recv_msg,
    send_msg,
)
from sglang.srt.weight_cache.schema import SNAPSHOT_REVISION, LoadSpec
from sglang.srt.weight_cache.sources.local_daemon import (
    LegacyIpcPublisher,
    LocalDaemonPublisher,
    LocalDaemonSource,
)
from sglang.srt.weight_cache.transport import (
    TORCH_IPC_BACKEND,
    VMM_FD_BACKEND,
    TorchIpcTransportBackend,
)
from sglang.srt.weight_cache.utils import cleanup_stale_daemon_files
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=7, suite="base-a-test-cpu")


def tearDownModule():
    # Release shared tensors held by mock cycles before VMM tests count open FDs.
    gc.collect()


def _model_config(
    *,
    hf_config=None,
    model_path="m",
    revision=None,
    quantization=None,
    dtype=torch.float32,
    is_draft_model=False,
    is_multimodal=False,
):
    hf_config = PretrainedConfig() if hf_config is None else hf_config
    return SimpleNamespace(
        hf_config=hf_config,
        hf_text_config=hf_config,
        model_path=model_path,
        revision=revision,
        quantization=quantization,
        dtype=dtype,
        is_draft_model=is_draft_model,
        is_multimodal=is_multimodal,
    )


@contextlib.contextmanager
def _runtime_context(*, tp_size=2, tp_rank=0, **server_args):
    with (
        get_context().override_server_args(tp_size=tp_size, **server_args),
        get_parallel().override(
            tp_rank=tp_rank,
            pp_rank=0,
            moe_dp_rank=0,
            moe_ep_rank=0,
            moe_dp_group=SimpleNamespace(world_size=1),
        ),
    ):
        yield


def _make_load_spec(
    model_config=None,
    *,
    checkpoint_id="rev1",
    draft_model_idx=None,
    **context,
):
    with _runtime_context(**context):
        return build_load_spec(
            model_config or _model_config(),
            checkpoint_id=checkpoint_id,
            device=torch.device("cpu"),
            draft_model_idx=draft_model_idx,
        )


def _make_message(**overrides):
    return msgspec.to_builtins(msgspec.structs.replace(_make_load_spec(), **overrides))


class TestProtocolFraming(CustomTestCase):
    """Length-prefixed MessagePack framing over a real socket pair."""

    def test_round_trip(self):
        a, b = socket.socketpair()
        with a, b:
            for payload in (
                {"type": "query_config", "accept_snapshot": True},
                {"type": "fetch_state", "accept_snapshot": False},
                {"status": "ok", "snapshot": True, "manifest": b"\x81\x00\xff"},
                {
                    "status": "ok",
                    "entries": {"x": {"shape": [1, 2, 3], "is_param": True}},
                    "allocation_sizes": [4096],
                },
            ):
                with self.subTest(payload=payload):
                    send_msg(a, payload)
                    self.assertEqual(recv_msg(b), payload)

    def test_multiple_messages_are_framed_independently(self):
        a, b = socket.socketpair()
        try:
            send_msg(a, {"type": "ping"})
            send_msg(a, {"type": "query_config"})
            self.assertEqual(recv_msg(b), {"type": "ping"})
            self.assertEqual(recv_msg(b), {"type": "query_config"})
        finally:
            a.close()
            b.close()

    def test_rejects_legacy_pickle_and_invalid_metadata(self):
        a, b = socket.socketpair()
        with a, b:
            for data in (
                pickle.dumps({"type": "ping"}),
                msgspec.msgpack.encode({"status": "ok", "allocation_sizes": ["4"]}),
                msgspec.msgpack.encode({"type": "query_config", "accept_snapshot": 1}),
                msgspec.msgpack.encode({"status": "ok", "snapshot": "false"}),
                msgspec.msgpack.encode({"status": "ok", "manifest": {}}),
                msgspec.msgpack.encode({"status": "ok", "unknown": True}),
            ):
                with self.subTest(data=data):
                    a.sendall(struct.pack("!I", len(data)) + data)
                    with self.assertRaises(msgspec.DecodeError):
                        recv_msg(b)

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


class TestLoadSpec(CustomTestCase):
    def test_the_spec_records_the_platform_and_snapshot_revision(self):
        from sglang.srt.platforms import current_platform

        with mock.patch.object(current_platform, "device_name", "cuda"):
            cuda_spec = _make_load_spec()
        with mock.patch.object(current_platform, "device_name", "rocm"):
            rocm_spec = _make_load_spec()
        self.assertEqual((cuda_spec.platform, rocm_spec.platform), ("cuda", "rocm"))
        self.assertEqual(cuda_spec.snapshot_revision, SNAPSHOT_REVISION)
        rev_spec = msgspec.structs.replace(
            cuda_spec, snapshot_revision=SNAPSHOT_REVISION + 1
        )
        for other in (rocm_spec, rev_spec):
            for include_rank in (True, False):
                self.assertNotEqual(
                    cuda_spec.digest(include_rank=include_rank),
                    other.digest(include_rank=include_rank),
                )

    def test_the_spec_records_the_code_that_post_processes_weights(self):
        import importlib.metadata

        from sglang.srt.weight_cache import protocol
        from sglang.version import __version__

        def version(name):
            if name == "flashinfer-python":
                return "1.2"
            raise importlib.metadata.PackageNotFoundError(name)

        protocol._code_versions.cache_clear()
        self.addCleanup(protocol._code_versions.cache_clear)
        with mock.patch.object(protocol.importlib.metadata, "version", version):
            stamp = protocol.compute_env_stamp()
        # A new release of sglang or of a kernel library starts cold.
        self.assertEqual(
            stamp["code_versions"], f"sglang={__version__};flashinfer-python=1.2"
        )

    def test_wire_schema_round_trips_and_rejects_unknown_fields(self):
        spec = _make_load_spec()
        wire = msgspec.json.encode(spec)
        self.assertEqual(msgspec.json.decode(wire, type=LoadSpec), spec)
        with self.assertRaisesRegex(msgspec.ValidationError, "model_path"):
            msgspec.convert({**msgspec.to_builtins(spec), "model_path": "m"}, LoadSpec)
        with self.assertRaises(AttributeError):
            spec.dtype = "torch.float16"

    def test_every_model_and_quantization_field_changes_both_digests(self):
        class OtherModel:
            vision_weight_prefixes = ("visual.",)

        self.enterContext(
            mock.patch(
                "sglang.srt.weight_cache.config.get_model_architecture",
                return_value=(OtherModel, "OtherModel"),
            )
        )
        base = _make_load_spec()
        quant_config = {"quant_method": "fp8", "weight_block_size": [128, 128]}
        checkpoint = tempfile.TemporaryDirectory()
        self.addCleanup(checkpoint.cleanup)
        with open(os.path.join(checkpoint.name, "hf_quant_config.json"), "w") as f:
            f.write("{}")
        Path(checkpoint.name, "model.safetensors").touch()
        other = _make_load_spec(
            _model_config(
                model_path=checkpoint.name,
                hf_config=PretrainedConfig(
                    architectures=["OtherModel"], quantization_config=quant_config
                ),
                dtype=torch.bfloat16,
                quantization="fp8",
                is_draft_model=True,
                is_multimodal=True,
            ),
            checkpoint_id="rev2",
            draft_model_idx=1,
            disaggregation_mode="decode",
        )
        self.assertEqual(other.role, "draft")
        self.assertTrue(other.model_class.endswith(".OtherModel"))
        self.assertEqual(other.model_arch, "OtherModel")
        self.assertEqual(other.dtype, "torch.bfloat16")
        self.assertEqual(other.quant_method, "fp8")
        self.assertEqual(other.quant_config_hash, hash_quant_config(quant_config))
        self.assertEqual(other.draft_model_idx, 1)
        self.assertTrue(other.skip_vision_tower)
        # Change each field in isolation. Several inputs change the HF hash too.
        fields = LoadSpec.__struct_fields__
        for field in fields[: fields.index("tp_size")]:  # model and quantization
            with self.subTest(field=field):
                self.assertNotEqual(getattr(base, field), getattr(other, field))
                changed = msgspec.structs.replace(
                    base, **{field: getattr(other, field)}
                )
                for include_rank in (True, False):
                    self.assertNotEqual(
                        base.digest(include_rank=include_rank),
                        changed.digest(include_rank=include_rank),
                    )

    def test_quantization_config_files_of_a_local_checkpoint_are_hashed(self):
        def spec(recipe, name="hf_quant_config.json", quantization="modelopt_fp8"):
            with tempfile.TemporaryDirectory() as checkpoint:
                Path(checkpoint, "model.safetensors").touch()
                if recipe is not None:
                    with open(os.path.join(checkpoint, name), "w") as f:
                        f.write(recipe)
                return _make_load_spec(
                    _model_config(model_path=checkpoint, quantization=quantization)
                )

        head = spec('{"quantization": {"exclude_modules": ["lm_head"]}}')
        mlp = spec('{"quantization": {"exclude_modules": ["model.layers.0.mlp"]}}')
        # The method name and the HF config are equal: only the file differs.
        self.assertEqual(
            load_spec_mismatches(msgspec.to_builtins(head), msgspec.to_builtins(mlp)),
            {"quant_files_hash": (head.quant_files_hash, mlp.quant_files_hash)},
        )
        for include_rank in (True, False):
            self.assertNotEqual(
                head.digest(include_rank=include_rank),
                mlp.digest(include_rank=include_rank),
            )
        # The same bytes in another directory are the same recipe.
        self.assertEqual(
            head, spec('{"quantization": {"exclude_modules": ["lm_head"]}}')
        )
        # The sidecar is read for an unquantized request too; other files are not.
        self.assertEqual(
            spec("{}", quantization=None).quant_files_hash,
            spec("{}").quant_files_hash,
        )
        for none in (spec(None), spec("{}", name="config.json"), _make_load_spec()):
            self.assertEqual(none.quant_files_hash, "")

    def test_quantization_config_files_are_chosen_as_the_loader_chooses_them(self):
        def file_hash(files, directory="ckpt", method_files=()):
            with tempfile.TemporaryDirectory() as tmp:
                checkpoint = os.path.join(tmp, directory)
                os.mkdir(checkpoint)
                for name, content in files.items():
                    if content is None:  # a link whose target is gone
                        os.symlink(os.path.join(tmp, "absent"), f"{checkpoint}/{name}")
                    else:
                        with open(os.path.join(checkpoint, name), "w") as f:
                            f.write(content)
                method = SimpleNamespace(get_config_filenames=lambda: method_files)
                with (
                    mock.patch(
                        "sglang.srt.weight_cache.config.get_quantization_config",
                        return_value=method,
                    ),
                    # only the quantization files count here (the loader cannot
                    # glob a directory named like "ckpt[1]")
                    mock.patch(
                        "sglang.srt.weight_cache.config._weight_files", return_value=""
                    ),
                ):
                    return _make_load_spec(
                        _model_config(model_path=checkpoint, quantization="fp8")
                    ).quant_files_hash

        sidecar = file_hash({"hf_quant_config.json": "a"})
        self.assertNotEqual(sidecar, "")
        # The directory name is taken literally, not as a glob pattern.
        self.assertEqual(
            file_hash({"hf_quant_config.json": "a"}, directory="ckpt[1]"), sidecar
        )
        # A file the loader does not look for is never opened or counted.
        self.assertEqual(
            file_hash({"hf_quant_config.json": "a", "old_hf_quant_config.json": None}),
            sidecar,
        )
        self.assertEqual(file_hash({"old_hf_quant_config.json": "b"}), "")
        # The method's own config files count, by the suffix the loader matches.
        own = ["quantize_config.json"]
        a = file_hash({"quantize_config.json": "a"}, method_files=own)
        b = file_hash({"quantize_config.json": "b"}, method_files=own)
        self.assertEqual(len({"", a, b}), 3)
        self.assertEqual(file_hash({"quantize_config.json": "a"}), "")

    def test_staged_checkpoint_keeps_the_spec(self):
        base = _make_load_spec()
        staged = _make_load_spec(
            _model_config(
                hf_config=PretrainedConfig(name_or_path="/tmp/staging"),
                model_path="/tmp/staging",
                revision="release-alias",
            )
        )
        self.assertEqual(base, staged)
        overridden = _make_load_spec(
            _model_config(hf_config=PretrainedConfig(hidden_size=128))
        )
        self.assertNotEqual(base.hf_config_hash, overridden.hf_config_hash)

    def test_checkpoint_id_is_required(self):
        with self.assertRaisesRegex(ValueError, "checkpoint ID"):
            _make_load_spec(checkpoint_id="")

    def test_daemon_checkpoint_id_names_the_requested_path_and_revision(self):
        for revision in (None, "v2"):
            with get_context().override_server_args(model_path="/m", revision=revision):
                self.assertEqual(json.loads(path_checkpoint_id()), ["/m", revision])

    def test_a_draft_is_another_load_than_its_target(self):
        # One checkpoint and one config, as for a standalone draft of the
        # target's own architecture: the role is the only field that differs.
        target = _make_load_spec()
        draft = _make_load_spec(_model_config(is_draft_model=True))
        self.assertEqual(
            load_spec_mismatches(
                msgspec.to_builtins(target), msgspec.to_builtins(draft)
            ),
            {"role": ("target", "draft")},
        )
        for include_rank in (True, False):
            self.assertNotEqual(
                target.digest(include_rank=include_rank),
                draft.digest(include_rank=include_rank),
            )

    def test_the_resolved_model_class_is_part_of_the_spec(self):
        def spec(model_impl, is_generation=True):
            hf_config = LlamaConfig(
                architectures=["LlamaForCausalLM"],
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=2,
                vocab_size=256,
            )
            model_config = _model_config(hf_config=hf_config)
            model_config.hf_text_config = hf_config
            model_config.model_impl = model_impl
            model_config.is_generation = is_generation
            model_config.is_multimodal = False
            return _make_load_spec(model_config)

        # One architecture string, two classes with other weight layouts.
        native, generic = spec("auto"), spec("transformers")
        self.assertEqual(
            load_spec_mismatches(
                msgspec.to_builtins(native), msgspec.to_builtins(generic)
            ),
            {"model_class": (native.model_class, generic.model_class)},
        )
        self.assertTrue(generic.model_class.endswith(".TransformersForCausalLM"))
        # Another request that resolves the same class is the same load.
        self.assertEqual(spec("sglang"), native)
        # The same request can resolve another class.
        embedding = spec("transformers", is_generation=False)
        self.assertTrue(embedding.model_class.endswith(".TransformersEmbeddingModel"))

    def test_an_unknown_role_is_refused(self):
        fields = msgspec.to_builtins(_make_load_spec())
        with self.assertRaisesRegex(ValueError, "^Unknown model role 'verifier'$"):
            LoadSpec(**{**fields, "role": "verifier"})
        with self.assertRaisesRegex(msgspec.ValidationError, "Invalid enum value"):
            msgspec.convert({**fields, "role": "verifier"}, LoadSpec)

    def test_parallel_config_comes_from_the_runtime_context(self):
        spec = _make_load_spec(tp_size=4, tp_rank=3)
        self.assertEqual((spec.tp_size, spec.tp_rank), (4, 3))
        self.assertEqual((spec.pp_size, spec.pp_rank), (1, 0))

    def test_pp_layer_partition_is_part_of_the_layout(self):
        def spec(partition, pp_size=2):
            with mock.patch.dict(os.environ):
                os.environ.pop("SGLANG_PP_LAYER_PARTITION", None)
                if partition is not None:
                    os.environ["SGLANG_PP_LAYER_PARTITION"] = partition
                return _make_load_spec(pp_size=pp_size)

        even, uneven = spec("2,2"), spec("1,3")
        self.assertEqual(
            (even.pp_layer_partition, uneven.pp_layer_partition), ("2,2", "1,3")
        )
        for include_rank in (True, False):
            self.assertNotEqual(
                even.digest(include_rank=include_rank),
                uneven.digest(include_rank=include_rank),
            )
        # Read as get_pp_indices reads it: the same integers are the same layout,
        # a single stage ignores the variable, and a malformed list is an error.
        self.assertEqual(spec("+1, 03"), uneven)
        self.assertIsNone(spec(None).pp_layer_partition)
        self.assertIsNone(spec("1,3", pp_size=1).pp_layer_partition)
        for malformed in ("1 2,3", "1,3,", "4"):
            with self.subTest(malformed=malformed):
                with self.assertRaises(ValueError):
                    spec(malformed)

    def test_moe_backends_come_from_the_published_config(self):
        # A dense model's engine never initializes the MoE flags; the daemon does.
        spec = _make_load_spec(moe_runner_backend="triton")
        self.assertEqual(spec.moe_runner_backend, "triton")
        self.assertEqual(get_moe_runner_backend().value, "auto")

    def test_rank_changes_only_the_shard_digest(self):
        spec = _make_load_spec()
        for field in ("tp_rank", "pp_rank", "moe_dp_rank", "moe_ep_rank"):
            with self.subTest(field=field):
                peer = msgspec.structs.replace(spec, **{field: 1})
                self.assertNotEqual(spec.digest(), peer.digest())
                self.assertEqual(
                    spec.digest(include_rank=False), peer.digest(include_rank=False)
                )

    def test_shared_load_settings_change_both_digests(self):
        spec = _make_load_spec()
        for other in (
            _make_load_spec(tp_size=4),
            msgspec.structs.replace(spec, flashinfer_cutedsl_swap_ab=True),
            msgspec.structs.replace(spec, fp4_gemm_runner_backend="flashinfer_trtllm"),
        ):
            self.assertNotEqual(spec.digest(), other.digest())
            self.assertNotEqual(
                spec.digest(include_rank=False), other.digest(include_rank=False)
            )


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

    def test_daemon_closes_before_decoding_handshake(self):
        client, daemon = self._socket_pair()
        with client, daemon:
            daemon.shutdown(socket.SHUT_WR)
            with self.assertRaisesRegex(ProtocolVersionError, "compatible SGLang"):
                handshake_with_daemon(client)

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
        self.daemon.config = _make_message()
        backend = TorchIpcTransportBackend()
        self.backend = SimpleNamespace(
            name=backend.name,
            send_fetch_state_response=mock.Mock(
                side_effect=backend.send_fetch_state_response
            ),
        )

        self.daemon.publisher = LegacyIpcPublisher(self.backend)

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
            self.assertEqual(handshake_with_daemon(client), self.backend.name)
            send_msg(
                client,
                {
                    "type": "fetch_state",
                    "protocol_version": version,
                    "config": self.daemon.config,
                },
            )
            response = recv_msg(client)
            handler.result(timeout=5)
            return response

    def test_matching_handshake_and_fetch_share_one_connection(self):
        response = self._fetch_after_handshake(PROTOCOL_VERSION)
        self.assertEqual(response["status"], "ok")
        self.assertEqual(response["config"], self.daemon.config)
        self.assertEqual(response["entries"], {})
        self.backend.send_fetch_state_response.assert_called_once()

    def _loader_fetch(self):
        from sglang.srt.configs.load_config import LoadConfig, LoadFormat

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
                    self.daemon._handle_connection(conn)

            source = LocalDaemonSource(
                LoadConfig(
                    load_format=LoadFormat.IPC_CACHE, weight_cache_socket=socket_path
                )
            )
            model_config = _model_config()
            device_config = SimpleNamespace(device=torch.device("cpu"))
            # The engine builds the daemon's LoadSpec (_make_message) itself.
            with (
                ThreadPoolExecutor(max_workers=1) as executor,
                _runtime_context(),
            ):
                daemon = executor.submit(serve_client)
                reader = source.discover_publication(
                    model_config=model_config,
                    device_config=device_config,
                    get_spec=_make_load_spec,
                    collective=False,
                )
                response = reader._fetch()
                daemon.result(timeout=5)
        return response

    def test_loader_fetches_from_the_daemon(self):
        response = self._loader_fetch()
        self.assertEqual(response["config"], self.daemon.config)
        self.assertEqual(response["transport_backend"], TORCH_IPC_BACKEND)
        self.backend.send_fetch_state_response.assert_called_once()

    @contextlib.contextmanager
    def _collective_client(self):
        group = mock.Mock(world_size=2, ranks=[0, 1], rank_in_group=0)
        group.all_gather_object.side_effect = lambda local: [local, local]
        loader = get_model_loader(
            LoadConfig(
                load_format=LoadFormat.IPC_CACHE,
                load_group=group,
                weight_cache_mode="client",
            )
        )
        self.daemon.publication_id = "v1"
        handlers = []

        def serve(conn):
            # A client rejecting a replacement daemon closes after the handshake.
            with conn, contextlib.suppress(ConnectionError):
                self.daemon._handle_connection(conn)

        def connect(_):
            client, server = socket.socketpair()
            client.settimeout(5)
            server.settimeout(5)
            handlers.append(executor.submit(serve, server))
            return client

        with (
            ThreadPoolExecutor(max_workers=1) as executor,
            _runtime_context(),
            mock.patch(
                "sglang.srt.weight_cache.snapshot_loader.snapshot_support",
                return_value=None,
            ),
            mock.patch(
                "sglang.srt.weight_cache.snapshot_loader.path_checkpoint_id",
                return_value="rev1",
            ),
            mock.patch.object(
                loader.sources[0], "_connect_to_daemon", side_effect=connect
            ),
            mock.patch(
                "sglang.srt.model_loader.loader.get_model_architecture",
                return_value=(torch.nn.Module, "Tiny"),
            ),
            mock.patch.object(torch.distributed, "get_backend", return_value="gloo"),
            mock.patch.object(torch.distributed, "monitored_barrier"),
        ):
            yield loader, group, SimpleNamespace(device=torch.device("cpu"))
            for handler in handlers:
                handler.result(timeout=5)

    def test_vmm_snapshot_admission(self):
        from sglang.srt.weight_cache import config

        spec = msgspec.structs.replace(
            _make_load_spec(),
            model_class="sglang.srt.models.qwen3.Qwen3ForCausalLM",
            dtype="torch.bfloat16",
        )
        moe = msgspec.structs.replace(
            spec, model_class="sglang.srt.models.qwen3_moe.Qwen3MoeForCausalLM"
        )
        ep = msgspec.structs.replace(moe, ep_size=2, ep_num_redundant_experts=2)
        with (
            _runtime_context(),
            mock.patch.object(config.current_platform, "is_cuda", return_value=True),
        ):
            for layout in (spec, moe, ep):
                self.assertTrue(config.supports_vmm_snapshot(layout, "auto"))
                fp16 = msgspec.structs.replace(layout, dtype="torch.float16")
                self.assertTrue(config.supports_vmm_snapshot(fp16, "auto"))
            trtllm = msgspec.structs.replace(
                moe, ep_size=2, moe_runner_backend="flashinfer_trtllm"
            )
            self.assertTrue(config.supports_vmm_snapshot(trtllm, "safetensors"))
            self.assertFalse(config.supports_vmm_snapshot(spec, "dummy"))
            for layout, fields in (
                (spec, dict(ep_size=2)),
                (spec, dict(model_class="other")),
                (spec, dict(dtype="torch.float32")),
                (ep, dict(quant_method="fp8")),
                (ep, dict(pp_size=2)),
                (ep, dict(dp_size=2)),
                (ep, dict(attn_cp_size=2)),
                (ep, dict(moe_a2a_backend="deepep")),
                (ep, dict(moe_runner_backend="deep_gemm")),
                (ep, dict(enable_eplb=True)),
                (trtllm, dict(dtype="torch.float16")),
                (trtllm, dict(ep_num_redundant_experts=2)),
                (trtllm, dict(init_expert_location="placement.json")),
            ):
                with self.subTest(fields=fields):
                    self.assertFalse(
                        config.supports_vmm_snapshot(
                            msgspec.structs.replace(layout, **fields), "auto"
                        )
                    )
        with (
            _runtime_context(),
            mock.patch.object(config.current_platform, "is_cuda", return_value=False),
        ):
            self.assertFalse(config.supports_vmm_snapshot(spec, "auto"))
            self.assertFalse(config.supports_vmm_snapshot(ep, "auto"))

    def test_snapshot_fetch_requires_both_rank_and_version(self):
        self.daemon.publisher = LocalDaemonPublisher(mock.Mock())
        self.daemon.publication_id = "v1"
        self.daemon.publisher.spec_digest = "rank0"
        for version, digest in (("v2", "rank0"), ("v1", "rank1")):
            reply = self._exchange(
                dict(
                    type="fetch_snapshot",
                    protocol_version=PROTOCOL_VERSION,
                    version=version,
                    spec_digest=digest,
                )
            )
            self.assertEqual(reply["status"], "error")
        reply = self._exchange(
            dict(
                type="fetch_state",
                protocol_version=PROTOCOL_VERSION,
                config=self.daemon.config,
            )
        )
        self.assertIn("Upgrade", reply["message"])
        self.daemon.publisher.transport.send.assert_not_called()

    def test_rejected_legacy_ipc_reader_releases_its_transport(self):
        """A rank rejection must release handles acquired during legacy discovery."""
        from sglang.srt.weight_cache.coordinator import RankMessage

        with (
            self._collective_client() as (loader, group, device),
            tempfile.TemporaryFile() as handle,
        ):
            reader = LegacyIpcReader(
                loader.load_config, handle, self.fail, discovery_key=b"legacy"
            )
            group.all_gather_object.side_effect = lambda local: [
                local,
                RankMessage(error="peer rejected publication"),
            ]
            with (
                mock.patch.object(
                    loader.sources[0], "discover_publication", return_value=reader
                ),
                self.assertRaisesRegex(RuntimeError, "peer rejected publication"),
            ):
                loader.load_model(model_config=_model_config(), device_config=device)
            self.assertTrue(handle.closed)

    def test_snapshot_lookup_rejects_invalid_metadata_before_construction(self):
        from sglang.srt.weight_cache.schema import SnapshotManifest
        from sglang.srt.weight_cache.snapshot_loader import WeightSnapshotLoader

        publisher = self.daemon.publisher = LocalDaemonPublisher(mock.Mock())
        with (
            self._collective_client() as (loader, group, device),
            mock.patch(
                "sglang.srt.weight_cache.sources.local_daemon.vmm_snapshot_support",
                return_value=None,
            ),
            mock.patch.object(WeightSnapshotLoader, "_build_skeleton") as build,
            mock.patch.object(loader, "_load_raw") as fallback,
            mock.patch.object(LegacyIpcReader, "install") as legacy,
        ):
            self.assertNotIn("manifest", self._exchange({"type": "query_config"}))
            # Invalid owner metadata must fail before decoding or fetching.
            publisher.encoded_manifest = b"unread"
            for pid, error in (
                (None, r"ValidationError.*\$\.pid"),
                (True, r"ValidationError.*\$\.pid"),
                (0, "invalid snapshot owner PID"),
                (-1, "invalid snapshot owner PID"),
            ):
                with (
                    self.subTest(pid=pid),
                    mock.patch(
                        "sglang.srt.weight_cache.daemon.os.getpid", return_value=pid
                    ),
                    self.assertRaisesRegex(RuntimeError, error),
                ):
                    loader.load_model(
                        model_config=_model_config(), device_config=device
                    )
            for version, digest in (
                ("v2", _make_load_spec().digest()),
                ("v1", "wrong rank"),
            ):
                publisher.stage(
                    tag=digest,
                    manifest=SnapshotManifest(
                        version=version,
                        spec_digest=digest,
                        storages={},
                        load_diff=b"",
                        attestation=b"",
                        source={},
                    ),
                )
                with (
                    self.subTest(version=version),
                    self.assertRaisesRegex(RuntimeError, "selected version and rank"),
                ):
                    loader.load_model(
                        model_config=_model_config(), device_config=device
                    )
            publisher.encoded_manifest = b""
            with self.assertRaisesRegex(RuntimeError, "DecodeError"):
                loader.load_model(model_config=_model_config(), device_config=device)
            build.assert_not_called()
            fallback.assert_not_called()
            legacy.assert_not_called()
            publisher.transport.send.assert_not_called()

    def test_snapshot_and_legacy_vmm_are_distinct_collective_choices(self):

        self.backend.name = VMM_FD_BACKEND
        with (
            self._collective_client() as (loader, group, device),
            mock.patch(
                "sglang.srt.weight_cache.sources.local_daemon.vmm_snapshot_support",
                return_value=None,
            ),
            mock.patch.object(LegacyIpcReader, "install") as legacy,
        ):
            loader._select_snapshot(
                group=group, model_config=_model_config(), device_config=device
            )
            peer = group.all_gather_object.call_args.args[0]
            group.all_gather_object.side_effect = lambda local: [local, peer]
            publisher = self.daemon.publisher = LocalDaemonPublisher(mock.Mock())
            # Disagree before a rank even decodes this manifest.
            publisher.encoded_manifest = b"metadata"
            with self.assertRaisesRegex(RuntimeError, "conflicting agreement"):
                loader.load_model(model_config=_model_config(), device_config=device)
            legacy.assert_not_called()
            publisher.transport.send.assert_not_called()

    def test_vmm_snapshot_replays_load_diff_through_daemon(self):
        from sglang.srt.weight_cache import snapshot_loader
        from sglang.srt.weight_cache.vmm_transport import VmmTransport

        # Use host byte copies in place of CUDA FDs. Run real publication,
        # socket discovery, load-diff preflight/install and validation.
        def build():
            return torch.nn.Linear(3, 2, bias=False).eval()

        def load(*, model, **kwargs):
            model.weight.data.copy_(torch.arange(6).view(2, 3))
            model.packed = model.weight.detach().T
            model.ready = True
            return model

        storage = mock.Mock(allocation_sizes=[])
        storage.prepare_export.return_value = {}
        spec = _make_load_spec()
        config = _model_config()
        with (
            self._collective_client() as (loader, group, device),
            mock.patch.object(
                snapshot_loader, "build_load_spec", wraps=build_load_spec
            ) as fingerprint,
            mock.patch(
                "sglang.srt.weight_cache.sources.local_daemon.vmm_snapshot_support",
                return_value=None,
            ),
            mock.patch.object(
                snapshot_loader,
                "get_model_loader",
                return_value=DefaultModelLoader(LoadConfig()),
            ),
            mock.patch.object(
                DefaultModelLoader, "construct_model", side_effect=lambda **kw: build()
            ),
            mock.patch.object(DefaultModelLoader, "load_weights", side_effect=load),
            mock.patch.object(
                snapshot_loader.WeightSnapshotLoader,
                "_build_skeleton",
                side_effect=lambda _: build().to("meta"),
            ),
            mock.patch.object(VmmTransport, "check_manifest"),
            mock.patch("torch.cuda.current_device", return_value=0),
            mock.patch("sglang.srt.weight_cache.vmm_transport.current_platform"),
            mock.patch(
                "sglang.srt.weight_cache.sources.local_daemon.start_daemon_liveness_watchdog"
            ) as watch,
        ):
            group.rank_in_group = 0
            publisher = LocalDaemonPublisher(VmmTransport(storage))
            owner = snapshot_loader.WeightSnapshotLoader(
                LoadConfig(load_group=None),
                publisher=publisher,
                spec=spec,
            )
            owner.load_model(model_config=config, device_config=device)
            manifest = owner.publish_snapshot()
            self.daemon.publisher = publisher
            self.daemon.publication_id = manifest.version
            model = loader.load_model(model_config=config, device_config=device)
            fingerprint.assert_called_once()
            self.assertTrue(model.ready)
            self.assertEqual(model.packed.tolist(), [[0, 3], [1, 4], [2, 5]])
            self.assertEqual(model.packed.data_ptr(), model.weight.data_ptr())
            watch.assert_called_once_with(os.getpid(), fatal=False)
            # Discovery and transfer each open one connection. The group
            # agrees on selection, manifest, preflight and the result once.
            self.assertEqual(loader.sources[0]._connect_to_daemon.call_count, 2)
            self.assertEqual(group.all_gather_object.call_count, 4)

            # A single rank piggybacks discovery on fetch_state and uses the
            # same source. Its private copy must be independent of this reader.
            with mock.patch.object(group, "world_size", 1):
                second = loader.load_model(model_config=config, device_config=device)
            self.assertTrue(second.ready)
            self.assertNotEqual(second.weight.data_ptr(), model.weight.data_ptr())
            self.assertEqual(second.packed.tolist(), model.packed.tolist())

            # A replacement daemon must reject the old publication before sending FDs.
            storage.send_fds.reset_mock()

            def restart(local):
                self.daemon.publication_id = "replacement"
                return [local, local]

            with (
                mock.patch.object(group, "all_gather_object", side_effect=restart),
                mock.patch.object(loader, "_load_raw") as fallback,
                self.assertRaisesRegex(
                    RuntimeError, "changed between lookup and fetch"
                ),
            ):
                loader.load_model(model_config=config, device_config=device)
            storage.send_fds.assert_not_called()
            fallback.assert_not_called()
            self.daemon.publication_id = manifest.version
            # This rank passes preflight. Only its peer rejects the skeleton.
            # The next vote must stop both ranks before any descriptors move.
            preflight = snapshot_loader.load_diff.check_install

            def peer_failure(*args, **kwargs):
                preflight(*args, **kwargs)
                group.all_gather_object.side_effect = lambda local: [
                    local,
                    snapshot_loader.RankMessage(error="bad peer diff"),
                ]

            with (
                mock.patch.object(
                    snapshot_loader.load_diff, "check_install", side_effect=peer_failure
                ),
                mock.patch.object(loader, "_load_raw") as fallback,
                self.assertRaisesRegex(RuntimeError, r"\[rank 1\] bad peer diff"),
            ):
                loader.load_model(model_config=config, device_config=device)
            storage.send_fds.assert_not_called()
            fallback.assert_not_called()

    def test_only_a_unanimous_publication_fetches_handles(self):
        with self._collective_client() as (loader, group, device):
            reader = loader._select_snapshot(
                group=group, model_config=_model_config(), device_config=device
            ).legacy_reader
            self.assertEqual(reader._fetch()["config"], self.daemon.config)
            # Replay the peer's v1 discovery while this rank sees v2 or a miss.
            peer = group.all_gather_object.call_args_list[0].args[0]
            group.all_gather_object.side_effect = lambda local: [local, peer]
            self.daemon.publication_id = "v2"
            for missing in (False, True):
                if missing:
                    loader.sources[0]._connect_to_daemon.side_effect = None
                    loader.sources[0]._connect_to_daemon.return_value = None
                with (
                    self.subTest(missing=missing),
                    self.assertRaisesRegex(RuntimeError, "conflicting agreement"),
                ):
                    loader._select_snapshot(
                        group=group, model_config=_model_config(), device_config=device
                    )
        self.backend.send_fetch_state_response.assert_called_once()

    def test_daemon_replaced_after_agreement_sends_no_handles(self):
        def restart(local):
            self.daemon.publication_id = "v2"
            return [local, local]

        with self._collective_client() as (loader, group, device):
            group.all_gather_object.side_effect = restart
            with self.assertRaisesRegex(
                RuntimeError, "changed between lookup and fetch"
            ):
                loader.load_model(model_config=_model_config(), device_config=device)
        self.backend.send_fetch_state_response.assert_not_called()

    def test_only_client_mode_falls_back_on_a_unanimous_miss(self):
        """A miss must allow disk loading of Cosmos3 weights under transformer/."""
        with (
            tempfile.TemporaryDirectory() as folder,
            self._collective_client() as (loader, group, device),
            mock.patch.object(
                loader.sources[0], "_connect_to_daemon", return_value=None
            ),
            mock.patch.object(
                DefaultModelLoader, "load_model", return_value=torch.nn.Identity()
            ) as raw,
        ):
            shard = Path(folder, "transformer", "model.safetensors")
            shard.parent.mkdir()
            shard.touch()
            args = dict(
                model_config=_model_config(model_path=folder), device_config=device
            )
            self.assertIs(loader.load_model(**args), raw.return_value)
            loader.load_config.weight_cache_mode = "daemon"
            with self.assertRaisesRegex(RuntimeError, "Required daemon missing"):
                loader.load_model(**args)
            raw.assert_called_once()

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
        self.backend.send_fetch_state_response.assert_not_called()

    def test_fetch_cannot_change_version_after_handshake(self):
        response = self._fetch_after_handshake(PROTOCOL_VERSION + 1)
        self.assertEqual(response["status"], "protocol_mismatch")
        self.backend.send_fetch_state_response.assert_not_called()

    def test_health_requests_still_work_after_a_rejected_client(self):
        self.assertEqual(
            self._exchange({"type": "fetch_state"})["status"], "protocol_mismatch"
        )
        self.assertEqual(self._exchange({"type": "ping"})["status"], "ok")
        response = self._exchange({"type": "query_config"})
        self.assertEqual(response["status"], "ok")
        self.assertEqual(response["config"], self.daemon.config)
        self.backend.send_fetch_state_response.assert_not_called()


class TestLoadSpecMismatches(CustomTestCase):
    def test_any_field_difference_is_reported(self):
        base = _make_message()
        for field, value in (
            ("checkpoint_id", "/models/other"),
            ("hf_config_hash", "changed"),
            ("dtype", "torch.bfloat16"),
            ("quant_method", "fp8"),
            ("quant_config_hash", "changed"),
            ("tp_rank", 1),
            ("moe_ep_rank", 1),
            ("attn_dp_size", 2),
            ("moe_dense_tp_size", 1),
            ("moe_a2a_backend", "mooncake"),
            ("moe_runner_backend", "flashinfer_trtllm_routed"),
            ("fp8_gemm_runner_backend", "cutlass"),
            ("platform", "other_platform"),
            ("device_capability", "0.0"),
            ("torch_version", "0.0.0"),
            ("code_versions", "sglang=0.0.0"),
            ("snapshot_revision", SNAPSHOT_REVISION + 1),
            ("rocm_moe_weight_layout", "aiter_16x16"),
        ):
            with self.subTest(field=field):
                other = {**base, field: value}
                self.assertEqual(
                    load_spec_mismatches(base, other), {field: (base[field], value)}
                )

    def test_missing_extra_and_older_fields_are_reported(self):
        base = _make_message()
        missing = dict(base)
        del missing["moe_dense_tp_size"]  # None on both sides by .get()
        self.assertEqual(
            load_spec_mismatches(base, missing), {"moe_dense_tp_size": (None, None)}
        )
        extra = {**base, "new_field": 1}
        self.assertEqual(load_spec_mismatches(base, extra), {"new_field": (None, 1)})
        # An older engine sends the flat CacheConfig.
        older = {"model_path": "m", "revision": "", "tp_rank": 0}
        self.assertIn("checkpoint_id", load_spec_mismatches(base, older))

    def test_daemon_serves_only_a_matching_engine(self):
        daemon = WeightCacheDaemon.__new__(WeightCacheDaemon)
        daemon.gpu_id = 0
        daemon.config = _make_message()
        backend = mock.Mock(name="torch_ipc")
        daemon.publisher = LegacyIpcPublisher(backend)
        for engine_config, served in (
            (_make_message(tp_rank=1), False),
            (_make_message(), True),
        ):
            with self.subTest(served=served):
                a, b = socket.socketpair()
                try:
                    send_msg(
                        b,
                        {
                            "type": "fetch_state",
                            "protocol_version": PROTOCOL_VERSION,
                            "config": engine_config,
                        },
                    )
                    daemon._handle_connection(a)
                    send = backend.send_fetch_state_response
                    self.assertEqual(send.called, served)
                    if not served:
                        response = recv_msg(b)
                        self.assertEqual(response["status"], "mismatch")
                        self.assertEqual(response["daemon_config"], daemon.config)
                finally:
                    a.close()
                    b.close()


class TestEngineFetchesFromTheDaemon(CustomTestCase):
    """The engine's request and its handling of the reply, over a real socket."""

    def _daemon(self, *, model_config=None, **overrides):
        model_config = model_config or _model_config()
        with _runtime_context(
            model_path=model_config.model_path,
            revision=model_config.revision,
            load_format=LoadFormat.AUTO.value,
        ):
            spec = build_load_spec(
                model_config,
                checkpoint_id=path_checkpoint_id(),
                device=torch.device("cpu"),
            )
        daemon = WeightCacheDaemon.__new__(WeightCacheDaemon)
        daemon.gpu_id = 0
        daemon.config = msgspec.to_builtins(msgspec.structs.replace(spec, **overrides))
        daemon.publisher = LegacyIpcPublisher(TorchIpcTransportBackend())
        return daemon

    def _fetch(self, daemon, *, model_config=None):
        model_config = model_config or _model_config()
        source = LocalDaemonSource(LoadConfig(load_format=LoadFormat.IPC_CACHE))
        with tempfile.TemporaryDirectory() as tmp:
            source.socket_path = os.path.join(tmp, "daemon.sock")
            server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            server.bind(source.socket_path)
            server.listen(1)
            server.settimeout(10)  # a fetch that never connects ends the thread

            def serve():
                conn, _ = server.accept()
                with conn:
                    daemon._handle_connection(conn)

            thread = threading.Thread(target=serve, daemon=True)
            thread.start()
            try:
                # The engine keeps its --load-format published; only its
                # LoadConfig is switched to IPC_CACHE.
                with _runtime_context(
                    model_path=model_config.model_path,
                    revision=model_config.revision,
                    load_format=LoadFormat.AUTO.value,
                ):
                    device = torch.device("cpu")
                    reader = source.discover_publication(
                        model_config=model_config,
                        device_config=SimpleNamespace(device=device),
                        get_spec=lambda: build_load_spec(
                            model_config,
                            checkpoint_id=path_checkpoint_id(),
                            device=device,
                        ),
                        collective=False,
                    )
                    return reader._fetch()
            finally:
                thread.join(10)
                server.close()

    def test_a_matching_daemon_serves_the_engine(self):
        daemon = self._daemon()
        result = self._fetch(daemon)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["config"], daemon.config)

    def test_the_daemon_serves_an_engine_with_a_different_context_length(self):
        daemon_config = _model_config(hf_config=PretrainedConfig(context_len=8192))
        engine_config = _model_config(hf_config=PretrainedConfig(context_len=4096))
        daemon = self._daemon(model_config=daemon_config)

        result = self._fetch(daemon, model_config=engine_config)

        self.assertEqual(result["status"], "ok")
        self.assertEqual(engine_config.hf_config.context_len, 4096)

    def test_a_mismatch_raises_with_daemon_and_engine_values(self):
        with self.assertRaises(RuntimeError) as ctx:
            self._fetch(self._daemon(tp_rank=1))
        self.assertIn("Daemon config mismatch", str(ctx.exception))
        self.assertIn("'tp_rank': (1, 0)", str(ctx.exception))

    def test_rejects_a_wrong_rank_reply_before_receiving_storage(self):
        daemon = self._daemon(tp_rank=1)

        def serve_wrong_rank(conn):
            recv_msg(conn)
            send_msg(conn, {"status": "ok", "protocol_version": PROTOCOL_VERSION})
            recv_msg(conn)
            send_msg(conn, {"status": "ok", "config": daemon.config})

        daemon._handle_connection = serve_wrong_rank
        with mock.patch.object(
            TorchIpcTransportBackend, "recv_fetch_state_response"
        ) as receive:
            with self.assertRaisesRegex(RuntimeError, "tp_rank"):
                self._fetch(daemon)
        receive.assert_not_called()

    def test_a_daemon_that_loaded_the_target_refuses_a_draft(self):
        with self.assertRaises(RuntimeError) as ctx:
            self._fetch(self._daemon(), model_config=_model_config(is_draft_model=True))
        self.assertIn("{'role': ('target', 'draft')}", str(ctx.exception))

    def test_daemon_rejects_a_checkpoint_path_and_revision_collision(self):
        with tempfile.TemporaryDirectory() as folder:
            model = _model_config(model_path=str(Path(folder) / "m"), revision="v2")
            other = _model_config(model_path=str(Path(folder) / "m@v2"))
            weight_stats = []
            for config, value in ((model, 1.0), (other, 2.0)):
                directory = Path(config.model_path)
                directory.mkdir()
                weight_file = directory / "model.safetensors"
                save_file({"weight": torch.full((1,), value)}, str(weight_file))
                os.utime(weight_file, ns=(1_000_000_000, 1_000_000_000))
                weight_stats.append(weight_file.stat())
            self.assertEqual(weight_stats[0].st_size, weight_stats[1].st_size)
            self.assertEqual(weight_stats[0].st_mtime_ns, weight_stats[1].st_mtime_ns)

            daemon = self._daemon(model_config=model)
            raw_loader = DefaultModelLoader(LoadConfig(load_format=LoadFormat.AUTO))
            source = DefaultModelLoader.Source(model.model_path, model.revision)
            with _runtime_context(model_path=model.model_path, revision=model.revision):
                weights = dict(raw_loader._get_weights_iterator(source))
            daemon.publisher.state_entries = TorchIpcTransportBackend().prepare_export(
                {"weight": (weights["weight"], True)}
            )

            result = self._fetch(daemon, model_config=model)
            imported = TorchIpcTransportBackend().import_tensor(
                result["entries"]["weight"]
            )
            torch.testing.assert_close(imported, torch.ones(1))
            with self.assertRaisesRegex(
                RuntimeError, "Daemon config mismatch.*'checkpoint_id'"
            ):
                self._fetch(daemon, model_config=other)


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

    def test_unreaped_daemon_does_not_block_restart(self):
        """In a container a failed engine may leave its daemon as a zombie.
        Signal zero succeeds until PID 1 reaps it, even though it cannot serve."""
        import subprocess

        ready, sock = map(Path, self._paths())
        with subprocess.Popen(["true"]) as proc:
            os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOWAIT)
            ready.write_text(f"pid={proc.pid}\n")
            sock.touch()
            cleanup_stale_daemon_files(self.KEY)
            self.assertFalse(ready.exists())
            self.assertFalse(sock.exists())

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


class TestLoadSpecRecordsTheExpertPlacement(CustomTestCase):
    def test_another_placement_is_another_spec(self):
        """The EPLB algorithm, redundant experts and --init-expert-location
        decide it; the daemon and the engine compute it before loading."""
        from sglang.srt.weight_cache import config

        def placement(physical_to_logical_map):
            metadata = (
                None
                if physical_to_logical_map is None
                else SimpleNamespace(
                    physical_to_logical_map=torch.tensor(physical_to_logical_map)
                )
            )
            with mock.patch(
                "sglang.srt.eplb.expert_location.get_global_expert_location_metadata",
                lambda: metadata,
            ):
                return config._expert_placement()

        self.assertEqual(placement(None), "")
        self.assertEqual(placement([[0, 1, 2]]), placement([[0, 1, 2]]))
        self.assertNotEqual(placement([[0, 1, 2]]), placement([[2, 1, 0]]))
        self.assertNotEqual(placement([[0, 1, 2]]), placement([[0], [1], [2]]))


class TestLoadSpecRecordsTheWeightFiles(CustomTestCase):
    def setUp(self):
        super().setUp()
        published = get_context().override_server_args(model_path="dummy")
        published.install()
        self.addCleanup(published.restore)

    def test_the_files_a_load_format_reads(self):
        """A daemon reading the .pt files of a directory and an engine that
        would read its .safetensors files load other weights."""
        from sglang.srt.weight_cache.config import weight_files_of

        with tempfile.TemporaryDirectory() as folder:
            for name, data in (
                ("model.safetensors", b"s" * 8),
                ("model.pt", b"p" * 8),
            ):
                with open(os.path.join(folder, name), "wb") as f:
                    f.write(data)
            auto = weight_files_of(folder, None, "auto")
            self.assertEqual(auto, weight_files_of(folder, None, "auto"))
            self.assertEqual(auto, weight_files_of(folder + "/.", None, "auto"))
            self.assertNotEqual(auto, weight_files_of(folder, None, "pt"))
            with open(os.path.join(folder, "model.safetensors"), "ab") as f:
                f.write(b"more")
            self.assertNotEqual(auto, weight_files_of(folder, None, "auto"))
        self.assertEqual(weight_files_of("org/model", None, "auto"), "")

    def test_checkpoint_fingerprint_skips_verification(self):
        from sglang.srt.model_loader.loader import RunaiModelStreamerLoader
        from sglang.srt.utils import model_file_verifier, runai_utils
        from sglang.srt.weight_cache.config import weight_files_of

        with tempfile.TemporaryDirectory() as folder:
            shard = Path(folder, "model.safetensors")
            shard.write_bytes(b"weights")
            model_config = _model_config(model_path=folder)
            checksum_source = "checksums.json"
            for load_format, loader_cls in (
                (LoadFormat.AUTO, DefaultModelLoader),
                (LoadFormat.RUNAI_STREAMER, RunaiModelStreamerLoader),
            ):
                with (
                    self.subTest(load_format=load_format),
                    _runtime_context(model_path=folder, model_checksum=checksum_source),
                    mock.patch.object(model_file_verifier, "verify") as verify,
                    mock.patch.object(
                        runai_utils, "list_safetensors", return_value=[str(shard)]
                    ),
                ):
                    self.assertTrue(weight_files_of(folder, None, load_format.value))
                    verify.assert_not_called()

                    loader = loader_cls(LoadConfig(load_format=load_format))
                    loader.download_model(model_config)
                    verify.assert_called_once_with(
                        model_path=folder, checksums_source=checksum_source
                    )

    def test_formats_that_read_the_same_files_match(self):
        """A daemon on --load-format auto and an engine on safetensors read the
        same files of a safetensors checkpoint, so they load the same weights;
        the format name must not keep them apart."""
        from sglang.srt.weight_cache.config import weight_files_of

        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "model.safetensors").write_bytes(b"s" * 8)
            self.assertEqual(
                weight_files_of(folder, None, "auto"),
                weight_files_of(folder, None, "safetensors"),
            )

    def test_a_copy_of_the_same_files_matches(self):
        """A re-downloaded or rsynced checkpoint keeps the names and sizes of
        its files, not their modification times."""
        from sglang.srt.weight_cache.config import weight_files_of

        with (
            tempfile.TemporaryDirectory() as first,
            tempfile.TemporaryDirectory() as copy,
        ):
            for folder, mtime in ((first, 1_000_000_000), (copy, 2_000_000_000)):
                path = Path(folder, "model.safetensors")
                path.write_bytes(b"s" * 8)
                os.utime(path, ns=(mtime, mtime))
            self.assertEqual(
                weight_files_of(first, None, "auto"),
                weight_files_of(copy, None, "auto"),
            )

    def test_a_format_that_finds_none_of_its_files_fails_as_the_load_would(self):
        """Unlike a format that reads no checkpoint file, which has the
        fingerprint of its name alone."""
        from sglang.srt.weight_cache.config import weight_files_of

        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "model.safetensors").write_bytes(b"s" * 8)
            with self.assertRaisesRegex(RuntimeError, "Cannot find any model weights"):
                weight_files_of(folder, None, "pt")
            self.assertTrue(weight_files_of(folder, None, "dummy"))


class TestDaemonServesOnlyCheckpointLoads(CustomTestCase):
    def test_a_format_that_selects_no_checkpoint_file_still_has_a_fingerprint(self):
        """The daemon serves every load format. A store (presharded,
        sharded_state), a remote source and dummy read no file of the
        checkpoint directory: their fingerprint is the format alone, so a
        daemon and an engine match only when they name the same format."""
        from sglang.srt.runtime_context import get_context
        from sglang.srt.weight_cache import daemon as daemon_module
        from sglang.srt.weight_cache.config import weight_files_of

        self.assertFalse(hasattr(daemon_module, "check_daemon_load_format"))
        published = get_context().override_server_args(model_path="dummy")
        published.install()
        self.addCleanup(published.restore)
        formats = ("presharded", "sharded_state", "remote", "remote_instance", "dummy")
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "model.safetensors")
            with open(path, "wb") as f:
                f.write(b"s" * 8)
            before = {fmt: weight_files_of(folder, None, fmt) for fmt in formats}
            with open(path, "ab") as f:
                f.write(b"more")
            after = {fmt: weight_files_of(folder, None, fmt) for fmt in formats}
            auto = weight_files_of(folder, None, "auto")
        self.assertEqual(before, after)  # no checkpoint file is in it
        self.assertEqual(len(set(before.values())), len(formats))
        self.assertNotIn("", before.values())
        self.assertNotIn(auto, before.values())

    def test_daemon_starts_with_a_local_runai_checkpoint(self):
        from sglang.srt.configs.model_config import ModelConfig
        from sglang.srt.configs.shared_experts import SharedExpertsConfig
        from sglang.srt.layers import moe
        from sglang.srt.layers.quantization import fp4_utils, fp8_utils, unquant
        from sglang.srt.model_loader.loader import RunaiModelStreamerLoader
        from sglang.srt.runtime_context import (
            ParallelContext,
            RuntimeContext,
            use_context,
        )
        from sglang.srt.utils import runai_utils
        from sglang.srt.weight_cache import daemon
        from sglang.srt.weight_cache.config import weight_files_of

        with tempfile.TemporaryDirectory() as folder:
            shard = Path(folder, "model-00001-of-00001.safetensors")
            unindexed = Path(folder, "extra.safetensors")
            save_file({"weight": torch.ones(1, 1)}, shard)
            save_file({"weight": torch.zeros(1, 1)}, unindexed)
            Path(folder, "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"weight": shard.name}})
            )
            model_config = _model_config(model_path=folder)
            model = torch.nn.Linear(1, 1, bias=False)
            with (
                use_context(RuntimeContext(ParallelContext())),
                get_context().override_server_args(
                    model_path=folder, load_format="runai_streamer"
                ) as server_args,
                get_parallel().override(moe_dp_group=SimpleNamespace(world_size=1)),
                mock.patch.object(
                    daemon, "current_platform", device_type="cpu"
                ) as platform,
                mock.patch.object(torch, "set_num_threads"),
                mock.patch.object(torch.cuda, "memory_reserved", return_value=0),
                mock.patch.object(WeightCacheDaemon, "_init_distributed"),
                mock.patch.object(
                    WeightCacheDaemon, "_initialize_eplb_expert_location_metadata"
                ),
                mock.patch.object(moe, "initialize_moe_config"),
                mock.patch.object(fp4_utils, "initialize_fp4_gemm_config"),
                mock.patch.object(fp8_utils, "initialize_fp8_gemm_config"),
                mock.patch.object(unquant, "initialize_bf16_gemm_config"),
                mock.patch.object(
                    ModelConfig, "from_server_args", return_value=model_config
                ),
                mock.patch(
                    "sglang.srt.model_loader.loader.resolve_model_shared_experts",
                    return_value=SharedExpertsConfig(),
                ),
                mock.patch.object(
                    runai_utils,
                    "list_safetensors",
                    return_value=[str(shard), str(unindexed)],
                ) as list_safetensors,
                mock.patch.object(
                    RunaiModelStreamerLoader, "load_model", return_value=model
                ) as load_model,
            ):
                platform.is_cuda_alike.return_value = True
                platform.get_device_uuid.return_value = "cpu-runai"
                cache = WeightCacheDaemon(server_args, gpu_id=0, tp_rank=0, pp_rank=0)
                cache.load()

                list_safetensors.assert_called_once_with(path=folder)
                load_model.assert_called_once()
                self.assertIn("weight", cache.publisher.state_entries)
                fingerprint = cache.config["weight_files"]
                self.assertTrue(fingerprint)
                unindexed.unlink()
                list_safetensors.return_value = [str(shard)]
                self.assertEqual(
                    fingerprint, weight_files_of(folder, None, "runai_streamer")
                )
                save_file({"weight": torch.ones(2, 2)}, shard)
                self.assertNotEqual(
                    fingerprint, weight_files_of(folder, None, "runai_streamer")
                )


class TestDaemonPlacesExpertsLikeTheEngine(CustomTestCase):
    def test_the_initial_map_is_set_without_eplb(self):
        """ModelRunner.maybe_init_expert_location_metadata always sets it: a
        static --init-expert-location map places the experts without EPLB too."""
        from sglang.srt.runtime_context import get_context, get_parallel
        from sglang.srt.weight_cache import daemon

        placed = []
        with (
            get_context().override_server_args(model_path="dummy"),  # no EPLB
            get_parallel().override(moe_ep_rank=0),
            mock.patch(
                "sglang.srt.eplb.expert_location."
                "compute_initial_expert_location_metadata",
                lambda model_config, moe_ep_rank: (model_config, moe_ep_rank),
            ),
            mock.patch(
                "sglang.srt.eplb.expert_location.set_global_expert_location_metadata",
                placed.append,
            ),
        ):
            daemon.WeightCacheDaemon._initialize_eplb_expert_location_metadata(
                None, "config"
            )
        self.assertEqual(placed, [("config", 0)])


class TestSharedWeightsRefuseInPlaceWriters(CustomTestCase):
    """While the weight cache is active the weights are the daemon's, shared
    with every co-attached engine: in-place writers refuse."""

    @staticmethod
    def _weight_cache(mode="client"):
        from sglang.srt.runtime_context import get_context

        return get_context().override_server_args(
            model_path="dummy", weight_cache_mode=mode
        )

    def test_moving_experts_refuses(self):
        from sglang.srt.eplb import expert_location_updater as updater

        with (
            self._weight_cache(),
            self.assertRaisesRegex(RuntimeError, "moving experts"),
        ):
            updater.ExpertLocationUpdater().update({}, None, [], nnodes=1, rank=0)

    def test_the_checker_reset_refuses(self):
        from sglang.srt.model_executor import weight_checker

        weight = torch.nn.Parameter(torch.ones(2), requires_grad=False)
        checker = weight_checker.WeightChecker.__new__(weight_checker.WeightChecker)
        with (
            mock.patch.object(
                weight_checker.WeightChecker,
                "_model_state",
                lambda self: [("w", weight)],
            ),
            self._weight_cache(),
            self.assertRaisesRegex(RuntimeError, "reset_tensors"),
        ):
            checker._reset_tensors()
        self.assertTrue(torch.equal(weight, torch.ones(2)))

    def test_writers_run_while_the_weight_cache_is_off(self):
        from sglang.srt.weight_cache.utils import assert_weight_cache_inactive

        with self._weight_cache("off"):
            assert_weight_cache_inactive("reset_tensors")


class TestLoaderProtocolVersion(CustomTestCase):
    def test_old_daemon_does_not_trigger_a_disk_fallback(self):
        from sglang.srt.configs.load_config import LoadConfig, LoadFormat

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
                    loader = get_model_loader(
                        LoadConfig(
                            load_format=LoadFormat.IPC_CACHE,
                            weight_cache_socket=socket_path,
                            weight_cache_mode=mode,
                        )
                    )
                    with (
                        ThreadPoolExecutor(max_workers=1) as executor,
                        mock.patch.object(loader, "_load_raw") as fallback,
                        mock.patch(
                            "sglang.srt.weight_cache.snapshot_loader.build_load_spec"
                        ) as build_load_spec,
                    ):
                        daemon = executor.submit(reply_as_old_daemon, listener)
                        with self.assertRaises(ProtocolVersionError):
                            loader.load_model(
                                model_config=_model_config(), device_config=None
                            )
                        daemon.result(timeout=5)
                    fallback.assert_not_called()
                    build_load_spec.assert_not_called()


class TestOwnerPreparesTheConfigLikeTheEngine(CustomTestCase):
    def _prepare(self, architectures, *, ple=False, is_draft_worker=False):
        from sglang.srt.model_executor.model_runner_components import load_model_utils

        model_config = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=architectures),
            hf_text_config=SimpleNamespace(),
        )
        offload = SimpleNamespace(
            ple_offload_embedding=ple,
            ple_offload_backend="memory",
            ple_offload_dir="/tables",
        )
        with mock.patch.object(
            load_model_utils, "get_exec", return_value=SimpleNamespace(offload=offload)
        ):
            load_model_utils.prepare_model_config_for_construction(
                model_config, is_draft_worker=is_draft_worker, device="cpu"
            )
        return vars(model_config.hf_text_config)

    def test_the_launch_settings_reach_the_hf_config(self):
        qwen4_exp = ["Qwen4ExpForConditionalGeneration"]
        self.assertEqual(
            self._prepare(qwen4_exp),
            {
                "ple_offload_embedding": False,
                "ple_offload_backend": "memory",
                "ple_offload_dir": "/tables",
            },
        )
        self.assertEqual(self._prepare(["LlamaForCausalLM"]), {})
        self.assertEqual(self._prepare(qwen4_exp, is_draft_worker=True), {})
        with self.assertRaisesRegex(ValueError, "only supports"):
            self._prepare(["LlamaForCausalLM"], ple=True)

    def test_the_daemon_refuses_only_a_host_ple_table(self):
        from sglang.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration
        from sglang.srt.weight_cache import daemon

        class Renamed(Qwen4ExpForConditionalGeneration):  # the native constructor
            pass

        class External(torch.nn.Module):  # registered under the Qwen4-Exp name
            pass

        qwen4_exp, llama = Qwen4ExpForConditionalGeneration, torch.nn.Module

        def builds(resolved, *, offload, layers):
            model_config = SimpleNamespace(
                # Both listed; the resolver picks one of them.
                hf_config=SimpleNamespace(
                    architectures=["LlamaForCausalLM", qwen4_exp.__name__]
                ),
                hf_text_config=SimpleNamespace(ple_layer_ids=layers),
            )
            exec_ = SimpleNamespace(
                offload=SimpleNamespace(ple_offload_embedding=offload)
            )
            with (
                mock.patch.object(daemon, "get_exec", return_value=exec_),
                mock.patch(
                    "sglang.srt.model_loader.utils.get_model_architecture",
                    return_value=(resolved, resolved.__name__),
                ),
            ):
                return daemon._builds_host_ple_table(model_config)

        self.assertTrue(builds(qwen4_exp, offload=True, layers=[1]))
        self.assertFalse(builds(qwen4_exp, offload=True, layers=[]))
        self.assertFalse(builds(qwen4_exp, offload=False, layers=[1]))
        # A config that lists Qwen4-Exp but resolves to another class builds none.
        self.assertFalse(builds(llama, offload=True, layers=[1]))
        # The class decides, not the name it is registered under.
        self.assertTrue(builds(Renamed, offload=True, layers=[1]))
        External.__name__ = qwen4_exp.__name__
        self.assertFalse(builds(External, offload=True, layers=[1]))

    def test_an_engram_model_is_identified_with_its_tokenizer(self):
        from sglang.srt.model_executor.model_runner_components import load_model_utils

        def prepare(tokenizer_path, layer_ids=(1,)):
            model_config = SimpleNamespace(
                hf_config=SimpleNamespace(architectures=["DeepseekV4ForCausalLM"]),
                hf_text_config=SimpleNamespace(engram_layer_ids=list(layer_ids)),
            )
            offload = SimpleNamespace(ple_offload_embedding=False)
            serving = SimpleNamespace(
                tokenizer_path=tokenizer_path, tokenizer_mode="auto"
            )
            with (
                mock.patch.object(
                    load_model_utils,
                    "get_exec",
                    return_value=SimpleNamespace(offload=offload),
                ),
                mock.patch.object(
                    load_model_utils, "get_serving", return_value=serving
                ),
                mock.patch.object(
                    load_model_utils,
                    "get_model",
                    return_value=SimpleNamespace(revision="r1"),
                ),
            ):
                load_model_utils.prepare_model_config_for_construction(
                    model_config, is_draft_worker=False, device="cpu"
                )
            return getattr(model_config.hf_text_config, "engram_tokenizer", None)

        self.assertEqual(prepare("/tokenizers/a"), ["/tokenizers/a", "r1", "auto"])
        self.assertNotEqual(prepare("/tokenizers/a"), prepare("/tokenizers/b"))
        self.assertIsNone(prepare("/tokenizers/a", layer_ids=()))


class TestTheEngineAndTheDaemonComputeOneSpec(CustomTestCase):
    """Start a daemon (WeightCacheDaemon.load) and an engine
    (load_model_with_memory_saver) from the same server args and checkpoint, and
    serve the engine's fetch from the daemon over a real socket. In daemon mode
    the engine refuses unless both computed an equal LoadSpec, so a step that
    writes into the model config on one side only turns this red."""

    def _load_both(self, hf_config, **server_args):
        from sglang.srt.configs.model_config import ModelConfig
        from sglang.srt.configs.shared_experts import SharedExpertsConfig
        from sglang.srt.layers import moe
        from sglang.srt.layers.quantization import fp4_utils, fp8_utils, unquant
        from sglang.srt.model_executor.model_runner_components import load_model_utils
        from sglang.srt.runtime_context import (
            ParallelContext,
            RuntimeContext,
            use_context,
        )
        from sglang.srt.weight_cache import daemon

        model = torch.nn.Linear(1, 1, bias=False)
        with tempfile.TemporaryDirectory() as folder:
            save_file({"weight": torch.ones(1, 1)}, Path(folder, "model.safetensors"))
            socket_path = os.path.join(folder, "daemon.sock")

            def model_config():
                # Each side builds its own from the server args.
                config = _model_config(
                    hf_config=copy.deepcopy(hf_config), model_path=folder
                )
                config.model_impl = "auto"
                config.is_generation = True
                return config

            with (
                use_context(RuntimeContext(ParallelContext())),
                get_context().override_server_args(
                    model_path=folder, **server_args
                ) as args,
                get_parallel().override(moe_dp_group=SimpleNamespace(world_size=1)),
                mock.patch.object(
                    daemon, "current_platform", device_type="cpu"
                ) as platform,
                mock.patch.object(torch, "set_num_threads"),
                mock.patch.object(torch.cuda, "memory_reserved", return_value=0),
                mock.patch.object(WeightCacheDaemon, "_init_distributed"),
                mock.patch.object(
                    WeightCacheDaemon, "_initialize_eplb_expert_location_metadata"
                ),
                mock.patch.object(moe, "initialize_moe_config"),
                mock.patch.object(fp4_utils, "initialize_fp4_gemm_config"),
                mock.patch.object(fp8_utils, "initialize_fp8_gemm_config"),
                mock.patch.object(unquant, "initialize_bf16_gemm_config"),
                mock.patch.object(
                    ModelConfig,
                    "from_server_args",
                    side_effect=lambda _: model_config(),
                ),
                mock.patch(
                    "sglang.srt.model_loader.loader.resolve_model_shared_experts",
                    return_value=SharedExpertsConfig(),
                ),
                mock.patch.object(DefaultModelLoader, "load_model", return_value=model),
                # Past the spec check, the engine maps the daemon's tensors.
                mock.patch(
                    "sglang.srt.weight_cache.legacy_ipc._initialize_model",
                    return_value=model,
                ),
                mock.patch.object(
                    LegacyIpcReader, "_install_from_cache", return_value=model
                ),
            ):
                platform.is_cuda_alike.return_value = True
                platform.get_device_uuid.return_value = "cpu-parity"
                cache = WeightCacheDaemon(args, gpu_id=0, tp_rank=0, pp_rank=0)
                cache.load()

                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
                    server.bind(socket_path)
                    server.listen(1)
                    server.settimeout(10)

                    def serve():
                        conn, _ = server.accept()
                        with conn:
                            cache._handle_connection(conn)

                    with ThreadPoolExecutor(max_workers=1) as executor:
                        served = executor.submit(serve)
                        loaded = load_model_utils.load_model_with_memory_saver(
                            model_config=model_config(),
                            load_config=LoadConfig(
                                load_format=LoadFormat.IPC_CACHE,
                                weight_cache_socket=socket_path,
                                weight_cache_mode="daemon",
                            ),
                            device="cpu",
                            gpu_id=0,
                            memory_saver_adapter=SimpleNamespace(
                                region=lambda *_, **__: contextlib.nullcontext()
                            ),
                            is_draft_worker=False,
                        )
                        served.result(timeout=10)
        return loaded.model, model

    def test_a_qwen4_exp_engine_attaches_with_its_ple_settings(self):
        hf_config = PretrainedConfig(architectures=["Qwen4ExpForConditionalGeneration"])
        loaded, served = self._load_both(hf_config, ple_offload_embedding=False)
        self.assertIs(loaded, served)

    def test_daemon_rejects_a_host_memory_ple_table_at_startup(self):
        hf_config = PretrainedConfig(
            architectures=["Qwen4ExpForConditionalGeneration"], ple_layer_ids=[1]
        )
        with self.assertRaisesRegex(RuntimeError, "PLE table in host memory"):
            self._load_both(hf_config, ple_offload_embedding=True)

    def test_an_engram_engine_attaches_with_its_tokenizer(self):
        hf_config = PretrainedConfig(
            architectures=["LlamaForCausalLM"], engram_layer_ids=[1]
        )
        loaded, served = self._load_both(hf_config)
        self.assertIs(loaded, served)


if __name__ == "__main__":
    unittest.main()
