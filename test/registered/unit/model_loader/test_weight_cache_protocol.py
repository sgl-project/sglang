"""
CPU-only unit tests for the weight cache protocol layer.

These cover the pure-Python logic that the GPU end-to-end test
(test_weight_cache_daemon.py) cannot exercise cheaply:

  - length-prefixed socket framing (send_msg/recv_msg) over socketpair()
  - LoadSpec: its sections, builder, digests and schema validation
  - the LoadSpec comparison between a daemon and its engines
  - quant-config hashing and method-name extraction
  - daemon spawn configuration and socket/ready path derivation
  - the IPC quantization allowlist (the gate that keeps silently-wrong
    quant methods off the zero-copy path)
  - stale-vs-live daemon file cleanup

They intentionally require no CUDA, no model download, and no daemon
process, so they run in the fast CPU suite and would catch a regression
in any of these branches before it reaches the expensive GPU path.
"""

import contextlib
import inspect
import os
import socket
import struct
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import msgspec
import torch
from transformers import LlamaConfig, PretrainedConfig

from sglang.srt.configs.load_config import LoadConfig, LoadFormat
from sglang.srt.environ import envs
from sglang.srt.layers.moe.utils import get_moe_runner_backend
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.weight_cache.config import build_load_spec, path_checkpoint_id
from sglang.srt.weight_cache.daemon import WeightCacheDaemon
from sglang.srt.weight_cache.protocol import (
    UnsupportedQuantForIPCError,
    check_ipc_quant_support,
    cleanup_stale_daemon_files,
    compute_global_rank,
    compute_local_gpu_id,
    get_quant_method_name,
    get_ready_path,
    get_socket_path,
    hash_quant_config,
    is_ipc_quant_supported,
    load_spec_mismatches,
    recv_msg,
    send_msg,
)
from sglang.srt.weight_cache.schema import LoadSpec
from sglang.srt.weight_cache.transport import (
    TORCH_IPC_BACKEND,
    create_daemon_transport_backend,
    resolve_daemon_transport,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


def _model_config(
    *,
    hf_config=None,
    model_path="m",
    revision=None,
    quantization=None,
    dtype=torch.float32,
    is_draft_model=False,
):
    return SimpleNamespace(
        hf_config=PretrainedConfig() if hf_config is None else hf_config,
        model_path=model_path,
        revision=revision,
        quantization=quantization,
        dtype=dtype,
        is_draft_model=is_draft_model,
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
    model_config=None, *, checkpoint_id="rev1", draft_model_idx=None, **context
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
    def test_default_transport_is_vmm_fd_off_npu(self):
        from sglang.srt.weight_cache.transport import VMM_FD_BACKEND

        for requested in (None, ""):
            self.assertEqual(resolve_daemon_transport(requested), VMM_FD_BACKEND)

    def test_unknown_transport_raises(self):
        with self.assertRaises(ValueError):
            resolve_daemon_transport("does_not_exist")
        with self.assertRaises(ValueError):
            create_daemon_transport_backend("does_not_exist", 0)

    def test_torch_ipc_needs_no_export_backend(self):
        self.assertEqual(
            create_daemon_transport_backend(TORCH_IPC_BACKEND, 0),
            (TORCH_IPC_BACKEND, None),
        )


class TestLoadSpec(CustomTestCase):
    def test_fields_in_section_order(self):
        self.assertEqual(
            LoadSpec.__struct_fields__,
            (
                # Model config.
                *("checkpoint_id", "model_arch", "model_class", "hf_config_hash"),
                "dtype",
                *("role", "draft_model_idx"),
                # Quantization config.
                *("quant_method", "quant_config_hash", "quant_files_hash"),
                "weight_files",
                # Parallel config: the layout.
                *("tp_size", "pp_size", "dp_size", "ep_size", "moe_dp_size"),
                *("attn_dp_size", "attn_cp_size", "moe_cp_size", "moe_dense_tp_size"),
                *("enable_dp_lm_head", "pp_layer_partition"),
                # Parallel config: this rank's shard.
                *("tp_rank", "pp_rank", "moe_dp_rank", "moe_ep_rank"),
                # Expert placement config.
                *("ep_num_redundant_experts", "enable_eplb", "init_expert_location"),
                "expert_placement",
                # Kernel config.
                *("moe_a2a_backend", "moe_runner_backend", "fp4_gemm_runner_backend"),
                *("fp8_gemm_runner_backend", "bf16_gemm_backend"),
                *("flashinfer_cutedsl_swap_ab", "enable_fp32_lm_head", "enable_lora"),
                # Environment.
                *("device_capability", "torch_version"),
            ),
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
            pass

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
        other = _make_load_spec(
            _model_config(
                model_path=checkpoint.name,
                hf_config=PretrainedConfig(
                    architectures=["OtherModel"], quantization_config=quant_config
                ),
                dtype=torch.bfloat16,
                quantization="fp8",
                is_draft_model=True,
            ),
            checkpoint_id="rev2",
            draft_model_idx=1,
        )
        self.assertEqual(other.role, "draft")
        self.assertTrue(other.model_class.endswith(".OtherModel"))
        self.assertEqual(other.model_arch, "OtherModel")
        self.assertEqual(other.dtype, "torch.bfloat16")
        self.assertEqual(other.quant_method, "fp8")
        self.assertEqual(other.quant_config_hash, hash_quant_config(quant_config))
        self.assertEqual(other.draft_model_idx, 1)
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
                with mock.patch(
                    "sglang.srt.weight_cache.config.get_quantization_config",
                    return_value=method,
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
        for revision, expected in ((None, "/m"), ("v2", "/m@v2")):
            with get_context().override_server_args(model_path="/m", revision=revision):
                self.assertEqual(path_checkpoint_id(), expected)
        with get_context().override_server_args(
            model_path="/m",
            revision="v2",
            speculative_draft_model_path="/d",
            speculative_draft_model_revision="r1",
        ):
            self.assertEqual(path_checkpoint_id(role="draft"), "/d@r1")
            self.assertEqual(path_checkpoint_id(role="target"), "/m@v2")
        # A STANDALONE draft of the target's own checkpoint names no path.
        with get_context().override_server_args(
            model_path="/m",
            revision="v2",
            speculative_draft_model_path=None,
            speculative_draft_model_revision=None,
        ):
            self.assertEqual(path_checkpoint_id(role="draft"), "/m@v2")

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


# What a daemon serves for a model that holds nothing: no storage, no bytes.
class TestLoadSpecMismatches(CustomTestCase):
    def test_identical_specs_match(self):
        self.assertEqual(load_spec_mismatches(_make_message(), _make_message()), {})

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
            ("fp8_gemm_runner_backend", "cutlass"),
            ("device_capability", "0.0"),
            ("torch_version", "0.0.0"),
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


class TestQuantConfigHashing(CustomTestCase):
    def test_none_hashes_to_empty(self):
        self.assertEqual(hash_quant_config(None), "")

    def test_dict_hash_is_deterministic_and_order_insensitive(self):
        h1 = hash_quant_config({"bits": 8, "group_size": 128})
        h2 = hash_quant_config({"group_size": 128, "bits": 8})
        self.assertEqual(h1, h2)
        self.assertNotEqual(h1, hash_quant_config({"bits": 4, "group_size": 128}))

    def test_hash_is_not_truncated(self):
        # A correctness gate must use the full SHA-256 digest, not a 16-char prefix.
        self.assertEqual(len(hash_quant_config({"bits": 8})), 64)

    def test_hash_does_not_embed_object_address(self):
        # Two distinct instances with identical public attrs must hash equal,
        # otherwise configs would mismatch across processes (the bug the
        # docstring warns about).
        class _Q:
            def __init__(self):
                self.bits = 8
                self.method = "fp8"

        self.assertEqual(hash_quant_config(_Q()), hash_quant_config(_Q()))

    def test_get_quant_method_name_variants(self):
        self.assertEqual(get_quant_method_name(None), "")
        self.assertEqual(get_quant_method_name("fp8"), "fp8")

        class _WithGetName:
            def get_name(self):
                return "gptq_marlin"

        class _WithName:
            name = "awq"

        self.assertEqual(get_quant_method_name(_WithGetName()), "gptq_marlin")
        self.assertEqual(get_quant_method_name(_WithName()), "awq")


class TestGlobalRankAndPaths(CustomTestCase):
    def test_compute_global_rank_formula(self):
        self.assertEqual(compute_global_rank(tp_size=4, pp_rank=0, tp_rank=3), 3)
        self.assertEqual(compute_global_rank(tp_size=4, pp_rank=1, tp_rank=0), 4)
        self.assertEqual(compute_global_rank(tp_size=4, pp_rank=2, tp_rank=1), 9)

    def test_socket_and_ready_paths_are_unique_per_device_uuid(self):
        self.assertNotEqual(get_socket_path("gpu-aaa"), get_socket_path("gpu-bbb"))
        self.assertTrue(get_socket_path("gpu-aaa").endswith("gpu-aaa.sock"))
        self.assertTrue(get_ready_path("gpu-aaa").endswith("gpu-aaa.ready"))

    def test_custom_template_with_device_uuid_placeholder_is_honored(self):
        with envs.SGLANG_WEIGHT_CACHE_SOCKET_TEMPLATE.override(
            "/custom/dir/{device_uuid}.custom-sock"
        ):
            self.assertEqual(
                get_socket_path("gpu-aaa"), "/custom/dir/gpu-aaa.custom-sock"
            )

    def test_template_missing_device_uuid_placeholder_raises(self):
        with envs.SGLANG_WEIGHT_CACHE_SOCKET_TEMPLATE.override(
            "/tmp/sglang_weight_cache_rank{global_rank}.sock"
        ):
            with self.assertRaises(ValueError):
                get_socket_path("gpu-aaa")

    def test_compute_local_gpu_id_honors_base_and_step(self):
        # Single-node TP=4: identity mapping rank -> gpu.
        self.assertEqual(
            compute_local_gpu_id(0, 2, pp_size_per_node=1, tp_size_per_node=4),
            2,
        )
        # base_gpu_id offsets every rank; gpu_id_step strides between them.
        self.assertEqual(
            compute_local_gpu_id(
                0, 2, pp_size_per_node=1, tp_size_per_node=4, base_gpu_id=4
            ),
            6,
        )
        self.assertEqual(
            compute_local_gpu_id(
                0, 2, pp_size_per_node=1, tp_size_per_node=4, gpu_id_step=2
            ),
            4,
        )


class TestDaemonLaunchConfiguration(CustomTestCase):
    def test_spawn_forwards_complete_server_args_without_projection(self):
        from sglang.srt.weight_cache import daemon

        # The spawn helper receives Engine's already-resolved ServerArgs. A
        # minimal namespace keeps this forwarding test CPU-only and
        # model-independent while covering the static DP/EP and EPLB fields
        # consumed by the daemon.
        server_args = SimpleNamespace(
            model_path="/models/demo",
            tp_size=8,
            pp_size=1,
            attn_dp_size=8,
            ep_size=8,
            moe_dp_size=2,
            enable_dp_lm_head=True,
            attn_cp_size=2,
            moe_dense_tp_size=1,
            moe_a2a_backend="mooncake",
            deepep_mode="low_latency",
            enable_eplb=True,
            ep_num_redundant_experts=72,
            load_format="safetensors",
            dtype="bfloat16",
            quantization="fp8",
            model_loader_extra_config='{"key": "value"}',
            trust_remote_code=True,
            revision="test-revision",
        )

        class FakeProcess:
            pid = 1234

            def start(self):
                pass

        class FakeContext:
            def Process(self, **kwargs):
                self.kwargs = kwargs
                return FakeProcess()

        fake_context = FakeContext()
        from unittest import mock

        with mock.patch.object(
            daemon.multiprocessing, "get_context", return_value=fake_context
        ) as get_context:
            result = daemon.spawn_weight_cache_daemon(
                server_args,
                gpu_id=3,
                tp_rank=3,
                pp_rank=0,
                dist_init_method="tcp://127.0.0.1:29500",
            )

        get_context.assert_called_once_with("spawn")
        self.assertIsInstance(result, FakeProcess)
        self.assertIs(fake_context.kwargs["target"], daemon.run_weight_cache_daemon)
        self.assertEqual(
            fake_context.kwargs["args"],
            (server_args, 3, 3, 0, "tcp://127.0.0.1:29500"),
        )


class TestIpcQuantAllowlist(CustomTestCase):
    def test_unquantized_is_supported(self):
        self.assertTrue(is_ipc_quant_supported("", None))

    def test_fp8_fp4_modelopt_and_mxfp4_are_supported(self):
        self.assertTrue(
            is_ipc_quant_supported("fp8", {"weight_block_size": [128, 128]})
        )
        # Load-diff replays post-load shape changes, so per-tensor FP8 and
        # ModelOpt FP8/FP4/mixed + MXFP4 are supported.
        self.assertTrue(is_ipc_quant_supported("fp8", {}))
        self.assertTrue(is_ipc_quant_supported("fp8", None))
        for method in (
            "modelopt",
            "modelopt_fp8",
            "modelopt_fp4",
            "modelopt_mixed",
            "mxfp4",
            "compressed-tensors",
            "compressed_tensors",
        ):
            self.assertTrue(is_ipc_quant_supported(method, None), method)

    def test_resolve_cache_quantization_reads_compression_config(self):
        from types import SimpleNamespace

        from sglang.srt.weight_cache.protocol import resolve_cache_quantization

        comp_cfg = {"quant_method": "compressed-tensors", "format": "float-quantized"}
        mc = SimpleNamespace(
            quantization="compressed-tensors",
            hf_config=SimpleNamespace(
                quantization_config=None, compression_config=comp_cfg
            ),
        )
        method, cfg = resolve_cache_quantization(mc)
        self.assertEqual(method, "compressed-tensors")
        self.assertEqual(cfg, comp_cfg)

    def test_unknown_method_rejected(self):
        self.assertFalse(is_ipc_quant_supported("gptq_marlin", None))
        self.assertFalse(is_ipc_quant_supported("awq", None))

    def test_check_raises_on_unsupported(self):
        with self.assertRaises(UnsupportedQuantForIPCError):
            check_ipc_quant_support("awq", None, where="client")
        with self.assertRaises(UnsupportedQuantForIPCError):
            check_ipc_quant_support("gptq_marlin", {}, where="daemon")

    def test_check_passes_on_supported(self):
        # Should not raise.
        check_ipc_quant_support("", None, where="daemon")
        check_ipc_quant_support(
            "fp8", {"weight_block_size": [128, 128]}, where="daemon"
        )
        check_ipc_quant_support("fp8", {}, where="daemon")
        for method in ("modelopt_fp8", "modelopt_fp4", "modelopt_mixed", "mxfp4"):
            check_ipc_quant_support(method, None, where="daemon")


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

    def test_no_files_is_noop(self):
        # Neither file present: must return quietly, not raise.
        cleanup_stale_daemon_files(self.KEY)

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


class TestDaemonDiscovery(CustomTestCase):
    def test_default_discovery_queries_device_uuid_for_the_caller_gpu(self):
        """Without an explicit --weight-cache-socket (the production default),
        discovery derives the socket from the caller's own gpu_id via
        get_device_uuid -- not silently GPU 0."""
        from sglang.srt.weight_cache.daemon_loader import CacheDaemonLoader

        loader = CacheDaemonLoader(
            LoadConfig(load_format=LoadFormat.IPC_CACHE, weight_cache_mode="client")
        )
        with mock.patch(
            "sglang.srt.platforms.current_platform.get_device_uuid",
            return_value="gpu-under-test",
        ) as get_uuid:
            path = loader._socket_path(SimpleNamespace(gpu_id=5))
        get_uuid.assert_called_once_with(5)
        self.assertEqual(path, get_socket_path("gpu-under-test"))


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
    def test_the_files_a_load_format_reads(self):
        """A daemon reading the .bin files of a directory and an engine that
        would read its .safetensors files load other weights."""
        from sglang.srt.runtime_context import get_context
        from sglang.srt.weight_cache.config import weight_files_of

        published = get_context().override_server_args(model_path="dummy")
        published.install()
        self.addCleanup(published.restore)
        with tempfile.TemporaryDirectory() as folder:
            for name, data in (
                ("model.safetensors", b"s" * 8),
                ("pytorch_model.bin", b"b" * 8),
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


class TestDaemonServesOnlyCheckpointLoads(CustomTestCase):
    def test_formats_of_processed_or_missing_weights_are_refused(self):
        from sglang.srt.configs.load_config import LoadFormat
        from sglang.srt.weight_cache.daemon import check_daemon_load_format

        for fmt in ("auto", "SAFETENSORS", LoadFormat.PT):
            check_daemon_load_format(fmt)
        for fmt in (
            LoadFormat.NPCACHE,  # a cache that may be stale
            SimpleNamespace(value="auto"),  # not a built-in format
            "presharded",
            "PRESHARDED",
            LoadFormat.SHARDED_STATE,
            LoadFormat.REMOTE,
            LoadFormat.REMOTE_INSTANCE,
            LoadFormat.DUMMY,
            "layered",
            # Streams weights the snapshot loader cannot publish.
            "runai_streamer",
        ):
            with (
                self.subTest(fmt=fmt),
                self.assertRaisesRegex(ValueError, "checkpoint"),
            ):
                check_daemon_load_format(fmt)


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


class TestWritesFollowWhereTheWeightsCameFrom(CustomTestCase):
    """#50943 D2: shared (zero-copy) weights refuse every in-place writer, an EPLB
    rebalance included; a model loaded from a snapshot refuses online weight
    updates; a raw load stays writable, with the weight cache on or off."""

    @staticmethod
    def _loader(origin, shared=False):
        from sglang.srt.weight_cache.snapshot_loader import SnapshotLoader

        loader = mock.Mock(spec=SnapshotLoader)
        loader.origin, loader.has_shared_weights = origin, shared
        loader.published_version = None  # publishes nothing from its memory
        return loader

    def test_the_policy(self):
        from sglang.srt.weight_cache.snapshot_loader import WeightsOrigin as O
        from sglang.srt.weight_cache.snapshot_loader import write_rejection

        cases = [  # origin, shared, update, refused
            (O.RAW, False, True, False),
            (O.RAW, False, False, False),
            (O.SNAPSHOT, False, True, True),
            (O.SNAPSHOT, False, False, False),
            (O.ZERO_COPY, True, True, True),
            (O.ZERO_COPY, True, False, True),
            (O.RAW, True, False, True),  # an owner that published shared storage
        ]
        for origin, shared, update, refused in cases:
            with self.subTest(origin=origin, shared=shared, update=update):
                loader = self._loader(origin, shared)
                rejection = write_rejection(loader, "op", update=update)
                self.assertEqual(rejection is not None, refused)
        self.assertIsNone(write_rejection(None, "op", update=True))
        self.assertIsNone(write_rejection(mock.Mock(), "op", update=True))
        # An owner whose version was not withdrawn on every rank refuses every
        # writer, whatever its sharing flag says.
        publishing = self._loader(O.RAW)
        publishing.published_version = "v1"
        self.assertIn("v1", write_rejection(publishing, "op", update=False))

    def test_moving_experts_refuses(self):
        from sglang.srt.eplb import expert_location_updater as updater
        from sglang.srt.weight_cache.snapshot_loader import WeightsOrigin

        shared = self._loader(WeightsOrigin.ZERO_COPY, shared=True)
        with self.assertRaisesRegex(RuntimeError, "moving experts"):
            updater.ExpertLocationUpdater(get_loader=lambda: shared).update(
                {}, None, [], nnodes=1, rank=0
            )

    def test_the_checker_reset_refuses(self):
        from sglang.srt.model_executor import weight_checker
        from sglang.srt.weight_cache.snapshot_loader import WeightsOrigin

        weight = torch.nn.Parameter(torch.ones(2), requires_grad=False)
        checker = weight_checker.WeightChecker.__new__(weight_checker.WeightChecker)
        shared = self._loader(WeightsOrigin.ZERO_COPY, shared=True)
        checker._get_loader = lambda: shared
        with (
            mock.patch.object(
                weight_checker.WeightChecker,
                "_model_state",
                lambda self: [("w", weight)],
            ),
            self.assertRaisesRegex(RuntimeError, "reset_tensors"),
        ):
            checker._reset_tensors()
        self.assertTrue(torch.equal(weight, torch.ones(2)))

    def test_a_weight_update_session_refuses_a_snapshot_load(self):
        from sglang.srt.model_executor.model_runner_components import weight_updater
        from sglang.srt.weight_cache.snapshot_loader import WeightsOrigin

        updater = weight_updater.WeightUpdater.__new__(weight_updater.WeightUpdater)
        runner = SimpleNamespace(loader=self._loader(WeightsOrigin.SNAPSHOT))
        object.__setattr__(updater, "get_model_runner", lambda: runner)  # frozen
        with self.assertRaisesRegex(RuntimeError, "begin_weight_update"):
            updater.begin_weight_update()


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

    def test_the_engine_and_the_daemon_prepare_before_identifying(self):
        from sglang.srt.model_executor.model_runner_components import load_model_utils

        call = "prepare_model_config_for_construction("
        engine = inspect.getsource(load_model_utils.load_model_with_memory_saver)
        self.assertLess(engine.index(call), engine.index("load_model("))
        daemon = inspect.getsource(WeightCacheDaemon)
        self.assertLess(daemon.index(call), daemon.index("build_load_spec("))
        # The dtype an engine serves below SM80, and the directory it downloads to.
        downgrade = daemon.index("maybe_downgrade_dtype_for_legacy_gpu(model_config=")
        self.assertLess(downgrade, daemon.index("build_load_spec("))
        self.assertIn("download_dir=get_model().download_dir", daemon)
        # It refuses a host-memory PLE table after preparing, before identifying.
        refusal = daemon.index("_builds_host_ple_table(model_config)")
        self.assertLess(daemon.index(call), refusal)
        self.assertLess(refusal, daemon.index("build_load_spec("))


class TestProcessLocalFields(CustomTestCase):
    def test_declarations_add_up_across_the_classes(self):
        from sglang.srt.weight_cache.schema import process_local_fields

        class Layer(torch.nn.Module):
            _process_local_fields = frozenset({"workspace"})

        class FusedLayer(Layer):
            _process_local_fields = frozenset({"locks"})

        class QuantMethod:  # not a module: a quantization method object
            _process_local_fields = frozenset({"problem_sizes"})

        self.assertEqual(process_local_fields(FusedLayer()), {"workspace", "locks"})
        self.assertEqual(process_local_fields(QuantMethod()), {"problem_sizes"})
        self.assertEqual(process_local_fields(torch.nn.Linear(2, 2)), frozenset())

    def test_a_registered_tensor_cannot_be_process_local(self):
        from sglang.srt.weight_cache.schema import process_local_fields

        class Layer(torch.nn.Module):
            _process_local_fields = frozenset({"scale"})

            def __init__(self):
                super().__init__()
                self.register_buffer("scale", torch.ones(1))

        with self.assertRaisesRegex(ValueError, "scale"):
            process_local_fields(Layer())


if __name__ == "__main__":
    unittest.main()
