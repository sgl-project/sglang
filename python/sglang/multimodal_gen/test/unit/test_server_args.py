import itertools
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import DEFAULT, Mock, patch

import zmq

from sglang.cli.utils import get_is_diffusion_model
from sglang.multimodal_gen.configs.attention_roles import AttentionRole
from sglang.multimodal_gen.configs.models.fsdp import (
    is_module_list_entry,
    is_module_list_entry_in,
    is_zimage_layer,
)
from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig
from sglang.multimodal_gen.configs.pipeline_configs.cosmos3 import Cosmos3Config
from sglang.multimodal_gen.configs.pipeline_configs.diffusers_generic import (
    DiffusersGenericPipelineConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.flux import (
    Flux2PipelineConfig,
    FluxPipelineConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.hunyuan import FastHunyuanConfig
from sglang.multimodal_gen.configs.pipeline_configs.joy_image import (
    JoyImageEditPipelineConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.krea2 import Krea2PipelineConfig
from sglang.multimodal_gen.configs.pipeline_configs.lingbot_world import (
    LingBotWorldCausalDMDConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.longcat_image import (
    LongCatImagePipelineConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.longlive2 import (
    LongLive2T2VConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.ltx_2 import (
    LTX2PipelineConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.ltx_2_5 import (
    LTX25PipelineConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.minimax_h3 import (
    FastH3PipelineConfig,
    MiniMaxH3PipelineConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.minimax_h3_vdn import (
    VDNH3PipelineConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.model_deployment_config import (
    ModelDeploymentConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.mova import MOVAPipelineConfig
from sglang.multimodal_gen.configs.pipeline_configs.qwen_image import (
    QwenImageEditPlus_2511_PipelineConfig,
    QwenImageLayeredPipelineConfig,
    QwenImagePipelineConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.qwen_image21 import (
    QwenImage21PipelineConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.sana_wm import (
    SanaWMPipelineConfig,
    SanaWMRealtimeConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.vidu_s3 import (
    ViduS3PipelineConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.wan import (
    FastWan2_2_TI2V_5B_Config,
    TurboWanT2V480PConfig,
    Wan2_2_I2V_A14B_Config,
    Wan2_2_T2V_A14B_Config,
    Wan2_2_TI2V_5B_Config,
    WanI2V480PConfig,
    WanI2V720PConfig,
    WanT2V480PConfig,
    WanT2V720PConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.zimage import ZImagePipelineConfig
from sglang.multimodal_gen.configs.sample.flux import FluxSamplingParams
from sglang.multimodal_gen.configs.task_type import ModelTaskType
from sglang.multimodal_gen.registry import (
    _get_config_info,
    get_non_diffusers_pipeline_name,
    is_pipeline_import_deferred,
)
from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.entrypoints.cli import generate as cli_generate
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.policy import (
    COMPONENT_OFFLOAD,
    LAYERWISE_OFFLOAD,
    RESIDENT,
    SNAPSHOT_OFFLOAD,
    normalize_component_residency,
    resolve_component_residency_mode,
    resolve_diffusers_pipeline_offload,
)
from sglang.multimodal_gen.runtime.models.dits.qwen_image import (
    QwenImageTransformer2DModel,
)
from sglang.multimodal_gen.runtime.pipelines.minimax_h3_pipeline import (
    MiniMaxH3Pipeline,
)
from sglang.multimodal_gen.runtime.platforms import (
    AttentionBackendEnum,
    current_platform,
)
from sglang.multimodal_gen.runtime.platforms.interface import DeviceCapability
from sglang.multimodal_gen.runtime.server_args import (
    MAX_SCHEDULER_RPC_TIMEOUT_S,
    ServerArgs,
)
from sglang.multimodal_gen.runtime.server_args import server_args as server_args_module
from sglang.multimodal_gen.runtime.utils.argparse import FlexibleArgumentParser
from sglang.multimodal_gen.test.unit.conftest import mock_cuda_platform
from sglang.srt.multimodal.media_io import (
    configure_media_url_security,
    media_url_security_config,
)

_UNSET = object()


def _make_cli_parser(add_args=ServerArgs.add_cli_args):
    parser = FlexibleArgumentParser()
    add_args(parser)
    return parser


def _parse_server_args_cli(
    argv,
    *,
    pipeline_config: PipelineConfig | None = None,
    patch_pipeline_config: bool = True,
    add_args=ServerArgs.add_cli_args,
    prog: tuple[str, ...] = ("sglang",),
    forced_args=None,
):
    parser = _make_cli_parser(add_args)
    with ExitStack() as stack:
        stack.enter_context(patch.object(sys, "argv", [*prog, *argv]))
        if patch_pipeline_config:
            stack.enter_context(
                patch.object(
                    PipelineConfig,
                    "from_kwargs",
                    return_value=pipeline_config or QwenImagePipelineConfig(),
                )
            )
        stack.enter_context(mock_cuda_platform())
        args, unknown_args = parser.parse_known_args(argv)
        if forced_args is not None:
            return ServerArgs.from_cli_args(args, unknown_args, forced_args=forced_args)
        return ServerArgs.from_cli_args(args, unknown_args)


def _from_dict_without_model_resolution(
    kwargs, pipeline_config: PipelineConfig | None = None
):
    pipeline_config = pipeline_config or QwenImagePipelineConfig()
    with (
        patch.object(PipelineConfig, "from_kwargs", return_value=pipeline_config),
        mock_cuda_platform(),
    ):
        return ServerArgs.from_dict(kwargs)


class TestServerArgsColdImport(unittest.TestCase):
    def test_public_entry_points_import_in_fresh_processes(self):
        modules = (
            "sglang.multimodal_gen.runtime.server_args",
            "sglang.multimodal_gen.test.runner.diffusion_suite_runner",
        )
        for module in modules:
            with self.subTest(module=module):
                result = subprocess.run(
                    [sys.executable, "-c", f"import {module}"],
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                self.assertEqual(result.returncode, 0, result.stderr)


class TestPlatformLifecycleHooks(unittest.TestCase):
    def test_server_args_applies_platform_defaults(self):
        with patch.object(
            current_platform, "apply_server_args_defaults"
        ) as apply_defaults:
            server_args = _from_dict_without_model_resolution(
                {"model_path": "test/model"}
            )

        apply_defaults.assert_called_once_with(server_args)


class TestExplicitCliArgs(unittest.TestCase):
    def test_prepare_uses_its_argv_not_process_flags(self):
        argv = [
            "--model-path",
            "test/model",
            "--mode=manual",
            "--dit-cpu-offload",
            "false",
        ]
        with (
            patch.object(sys, "argv", ["host-program", "--port", "12345"]),
            patch.object(ServerArgs, "from_dict", side_effect=lambda kwargs: kwargs),
        ):
            kwargs = server_args_module.prepare_server_args(argv)
        self.assertEqual(kwargs["model_path"], "test/model")
        self.assertEqual(kwargs["performance_mode"], "manual")
        self.assertIs(kwargs["dit_cpu_offload"], False)
        self.assertNotIn("port", kwargs)
        self.assertEqual(
            kwargs["_explicit_arg_names"],
            {"model_path", "performance_mode", "dit_cpu_offload"},
        )

    def test_registered_aliases_use_their_destination(self):
        parser = _make_cli_parser()
        for argv, field, value in (
            (["--pipeline", "CustomPipeline"], "pipeline_class_name", "CustomPipeline"),
            (["--mode=manual"], "performance_mode", "manual"),
            (["--cfg-parallel-size", "1"], "cfg_parallel_degree", 1),
            (["--dp", "2"], "dp_size", 2),
            (
                ["--layerwise-offload-modules", "transformer"],
                "layerwise_offload_components",
                ["transformer"],
            ),
        ):
            with self.subTest(argv=argv), patch.object(sys, "argv", ["sglang", *argv]):
                parsed, unknown = parser.parse_known_args(argv)
                self.assertEqual(
                    ServerArgs.get_provided_args(parsed, unknown), {field: value}
                )

    def test_abbreviated_flags_keep_their_value(self):
        """argparse accepts an unambiguous prefix of a flag (--tp 2 sets tp_size);
        the value must count as provided instead of being dropped for the default."""
        parser = _make_cli_parser()
        for argv, field, value in (
            (["--tp", "2"], "tp_size", 2),
            (["--num-gpu=4"], "num_gpus", 4),
        ):
            with self.subTest(argv=argv), patch.object(sys, "argv", ["sglang", *argv]):
                parsed, unknown = parser.parse_known_args(argv)
                self.assertEqual(getattr(parsed, field), value)
                self.assertEqual(unknown, [])
                self.assertEqual(
                    ServerArgs.get_provided_args(parsed, unknown), {field: value}
                )

    def test_full_flag_registered_later_is_not_taken_for_an_abbreviation(self):
        """A flag another module adds to the same parser is matched exactly by
        argparse; it must not be resolved to a server flag it happens to prefix."""
        parser = _make_cli_parser()
        parser.add_argument("--tp", type=int)
        argv = ["--tp", "2"]
        with patch.object(sys, "argv", ["sglang", *argv]):
            parsed, unknown = parser.parse_known_args(argv)
            self.assertIsNone(parsed.tp_size)
            self.assertEqual(ServerArgs.get_provided_args(parsed, unknown), {"tp": 2})


class _CudaPlatformTestCase(unittest.TestCase):
    def setUp(self):
        super().setUp()
        # Residency queries inspect the platform after argument construction too.
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(mock_cuda_platform())


class TestSchedulerEndpoints(unittest.TestCase):
    def test_host_normalization_preserves_replica_ports(self):
        """The scheduler ingress is an unauthenticated pickle-RPC endpoint; it must
        never follow a wildcard --host (see ServerArgs.scheduler_endpoint_for)."""
        args = _from_dict_without_model_resolution({"model_path": "test/model"})
        args.dp_size = 2
        args.scheduler_port = 23000
        for host, expected_host in (
            (None, "127.0.0.1"),
            ("localhost", "127.0.0.1"),
            ("::", "127.0.0.1"),
            ("::1", "127.0.0.1"),
            ("2001:db8::1", "127.0.0.1"),
            ("0.0.0.0", "127.0.0.1"),
            ("127.0.0.1", "127.0.0.1"),
            ("192.0.2.1", "192.0.2.1"),
            ("scheduler.example", "scheduler.example"),
        ):
            for ports in (None, [23100, 23200]):
                with self.subTest(host=host, ports=ports):
                    args.host = host
                    args.scheduler_ports = ports
                    expected = [
                        f"tcp://{expected_host}:{port}"
                        for port in (ports or [23000, 23001])
                    ]
                    self.assertEqual(args.scheduler_endpoint, expected[0])
                    self.assertEqual(args.scheduler_endpoints, expected)
                    for replica, endpoint in enumerate(expected):
                        self.assertEqual(args.scheduler_endpoint_for(replica), endpoint)

    def test_wildcard_and_ipv6_http_hosts_allow_internal_zmq_round_trip(self):
        args = _from_dict_without_model_resolution({"model_path": "test/model"})
        args.scheduler_port = 0
        args.scheduler_ports = None
        for host, http_host in (
            ("0.0.0.0", "127.0.0.1"),
            ("::", "[::1]"),
            ("::1", "[::1]"),
        ):
            with self.subTest(host=host), zmq.Context() as context:
                args.host = host
                args.scheduler_port = 0
                self.assertEqual(args.url(), f"http://{http_host}:{args.port}")
                with (
                    context.socket(zmq.REP) as receiver,
                    context.socket(zmq.REQ) as sender,
                ):
                    for socket in (receiver, sender):
                        socket.setsockopt(zmq.LINGER, 0)
                        socket.setsockopt(zmq.RCVTIMEO, 2000)
                        socket.setsockopt(zmq.SNDTIMEO, 2000)
                    receiver.bind(args.scheduler_endpoint)
                    bound_endpoint = receiver.getsockopt_string(zmq.LAST_ENDPOINT)
                    self.assertTrue(bound_endpoint.startswith("tcp://127.0.0.1:"))
                    args.scheduler_port = int(bound_endpoint.rsplit(":", 1)[1])
                    sender.connect(args.scheduler_endpoint)
                    sender.send(b"ping")
                    self.assertEqual(receiver.recv(), b"ping")
                    receiver.send(b"pong")
                    self.assertEqual(sender.recv(), b"pong")


class TestServerArgsPathExpansion(_CudaPlatformTestCase):
    def test_tilde_model_path_is_expanded(self):
        args = _from_dict_without_model_resolution({"model_path": "~/fake/local/model"})
        expected = os.path.expanduser("~/fake/local/model")
        self.assertEqual(args.model_path, expected)
        self.assertFalse(args.model_path.startswith("~"))

    def test_absolute_path_is_unchanged(self):
        args = _from_dict_without_model_resolution({"model_path": "/data/my-model"})
        self.assertEqual(args.model_path, "/data/my-model")

    def test_numa_node_cli_takes_one_node_per_gpu(self):
        server_args = _parse_server_args_cli(
            ["--model-path", "/fake", "--numa-node", "0", "1"]
        )
        self.assertEqual(server_args.numa_node, [0, 1])

    def test_media_url_flags_configure_the_process_policy_at_parse(self):
        argv = [
            "--model-path",
            "/fake",
            "--allowed-media-domains",
            "Media.Example",
            "--allowed-local-media-paths",
            "/synthetic-media",
            "--no-allow-local-media-files",
            "--allow-private-media-hosts",
            "--media-url-max-file-size-mb",
            "7",
            "--media-url-timeout",
            "3",
        ]
        try:
            _parse_server_args_cli(argv)
            self.assertEqual(
                media_url_security_config(),
                (["media.example"], 7, 3.0, False, True, ["/synthetic-media"]),
            )
        finally:
            configure_media_url_security()

    def test_component_paths_are_expanded_before_pipeline_resolution(self):
        args = _from_dict_without_model_resolution(
            {
                "model_path": "/data/my-model",
                "component_paths": {"vae": "~/fake/local/vae"},
            }
        )

        self.assertEqual(
            args.component_paths["vae"], os.path.expanduser("~/fake/local/vae")
        )

    def test_component_weight_file_keeps_base_component_config(self):
        args = _from_dict_without_model_resolution(
            {
                "model_path": "/data/my-model",
                "component_paths": {
                    "text_encoder": "owner/repo/text_encoder/model.safetensors",
                    "audio_vae": "owner/repo/vae/audio.safetensors",
                    "vae": "owner/repo/vae",
                },
            }
        )

        self.assertEqual(args.component_paths, {"vae": "owner/repo/vae"})
        self.assertEqual(
            args.component_weights_paths,
            {
                "text_encoder": "owner/repo/text_encoder/model.safetensors",
                "audio_vae": "owner/repo/vae/audio.safetensors",
            },
        )

    def test_any_explicit_component_weight_file_keeps_base_config(self):
        args = _from_dict_without_model_resolution(
            {
                "model_path": "/data/my-model",
                "component_paths": {
                    "conditioning_projection": "owner/repo/projection.safetensors"
                },
            }
        )

        self.assertEqual(args.component_paths, {})
        self.assertEqual(
            args.component_weights_paths,
            {"conditioning_projection": "owner/repo/projection.safetensors"},
        )

    def test_component_attention_backends_are_normalized(self):
        args = _from_dict_without_model_resolution(
            {
                "model_path": "/data/my-model",
                "component_attention_backends": "text-encoder=torch_sdpa,transformer=fa3",
            }
        )

        self.assertEqual(
            args.component_attention_backends,
            {"text_encoder": "torch_sdpa", "transformer": "fa"},
        )
        self.assertEqual(
            args._requested_component_attention_backends,
            args.component_attention_backends,
        )

    def test_pipeline_attention_default_is_not_an_explicit_override(self):
        args = _from_dict_without_model_resolution(
            {"model_path": "/data/my-model"},
            pipeline_config=LTX2PipelineConfig(),
        )

        self.assertEqual(
            args.component_attention_backends, {"text_encoder": "torch_sdpa"}
        )
        self.assertFalse(args.has_requested_component_attention_backends())

    def test_component_attention_backend_lookup(self):
        args = _from_dict_without_model_resolution(
            {
                "model_path": "/data/my-model",
                "component_attention_backends": {"text_encoder": "torch_sdpa"},
            }
        )

        backend, matched_key = args.resolve_component_attention_backend(
            "text_encoder", "transformer"
        )

        self.assertEqual(backend.name, "TORCH_SDPA")
        self.assertEqual(matched_key, "text_encoder")

    def _fasth3_args(self, capability=(9, 0), **kwargs):
        with patch(
            "sglang.multimodal_gen.runtime.platforms.current_platform.get_device_capability",
            return_value=DeviceCapability(*capability),
        ):
            return _from_dict_without_model_resolution(
                {"model_path": "FastVideo/FastVideo-FastH3-8-Step-V2", **kwargs},
                pipeline_config=FastH3PipelineConfig(),
            )

    def test_fasth3_selects_vsa_h3_for_the_transformer(self):
        for capability in ((8, 0), (9, 0), (10, 0), (10, 3)):
            # Check configuration selection without importing a GPU backend.
            with (
                self.subTest(capability=capability),
                patch(
                    "sglang.multimodal_gen.runtime.layers.attention.selector.get_attn_backend"
                ) as get_attn_backend,
            ):
                args = self._fasth3_args(capability)
                self.assertEqual(
                    args.component_attention_backends,
                    {"transformer": "video_sparse_attn_h3"},
                )
                get_attn_backend.assert_called_once()
                self.assertEqual(
                    get_attn_backend.call_args.kwargs["selected_attention_backend"],
                    AttentionBackendEnum.VIDEO_SPARSE_ATTN_H3,
                )
                self.assertTrue(
                    get_attn_backend.call_args.kwargs[
                        "attention_requirements"
                    ].packed_varlen
                )

    def test_fasth3_keeps_a_requested_or_incompatible_transformer_backend(self):
        cases = (
            ({"component_attention_backends": {"transformer": "fa"}}, (9, 0)),
            ({"attention_backend": "fa"}, (9, 0)),
            ({"enable_torch_compile": True}, (9, 0)),
            ({"component_attention_backends": {"transformer": "fa"}}, (8, 0)),
            ({"attention_backend": "fa"}, (8, 0)),
            ({"enable_torch_compile": True}, (8, 0)),
            ({}, (8, 6)),
            ({}, (8, 9)),
        )
        for kwargs, capability in cases:
            with self.subTest(kwargs=kwargs, capability=capability):
                args = self._fasth3_args(capability, **kwargs)
                self.assertEqual(
                    args.component_attention_backends,
                    kwargs.get("component_attention_backends", {}),
                )

    def test_invalid_component_attention_backend_raises(self):
        with self.assertRaises(ValueError):
            _from_dict_without_model_resolution(
                {
                    "model_path": "/data/my-model",
                    "component_attention_backends": {"text_encoder": "bad_backend"},
                }
            )
        with self.assertRaises(ValueError):
            _from_dict_without_model_resolution(
                {
                    "model_path": "/data/my-model",
                    "component_attention_backends": "text_encoder",
                }
            )

    def test_dynamic_component_attention_backend_cli_args(self):
        server_args = _parse_server_args_cli(
            [
                "--model-path",
                "/fake",
                "--component-attention-backends.text-encoder",
                "torch_sdpa",
            ]
        )

        self.assertEqual(
            server_args.component_attention_backends, {"text_encoder": "torch_sdpa"}
        )

    def test_role_qualified_component_keys_are_normalized(self):
        args = _from_dict_without_model_resolution(
            {
                "model_path": "/data/my-model",
                "component_attention_backends": (
                    "transformer.self=sage_attn,transformer.cross=fa3"
                ),
            }
        )

        # Role-qualified entries must not leak into the flat component map, or
        # every consumer that looks a component up by name would see them.
        self.assertEqual(args.component_attention_backends, {})
        self.assertEqual(
            args.component_attention_backend_roles,
            {"transformer": {"self": "sage_attn", "cross": "fa"}},
        )

    def test_role_and_component_wide_keys_are_split(self):
        args = _from_dict_without_model_resolution(
            {
                "model_path": "/data/my-model",
                "component_attention_backends": (
                    "text_encoder=torch_sdpa,transformer=fa,transformer.cross=fa3"
                ),
            }
        )

        self.assertEqual(
            args.component_attention_backends,
            {"text_encoder": "torch_sdpa", "transformer": "fa"},
        )
        self.assertEqual(
            args.component_attention_backend_roles,
            {"transformer": {"cross": "fa"}},
        )

    def test_role_qualified_component_normalizes_hyphenated_component(self):
        args = _from_dict_without_model_resolution(
            {
                "model_path": "/data/my-model",
                "component_attention_backends": "text-encoder.cross=torch_sdpa",
            }
        )

        self.assertEqual(args.component_attention_backends, {})
        self.assertEqual(
            args.component_attention_backend_roles,
            {"text_encoder": {"cross": "torch_sdpa"}},
        )

    def test_invalid_component_attention_role_raises(self):
        with self.assertRaises(ValueError):
            _from_dict_without_model_resolution(
                {
                    "model_path": "/data/my-model",
                    "component_attention_backends": {"transformer.bogus": "fa"},
                }
            )

    def test_dynamic_component_precision_cli_args(self):
        server_args = _parse_server_args_cli(
            [
                "--model-path",
                "/fake",
                "--component-precisions.text-encoder-2",
                "fp32",
            ]
        )

        self.assertEqual(server_args.component_precisions, {"text_encoder_2": "fp32"})

    def test_forced_args_win_over_the_cli_and_the_config_file(self):
        from sglang.multimodal_gen.runtime.entrypoints.cli.serve import (
            add_multimodal_gen_serve_args,
        )

        with tempfile.NamedTemporaryFile("w", suffix=".yaml") as config:
            config.write("load_diffusion_decoder: false\n")
            config.flush()
            argv = ["--model-path", "/fake", "--config", config.name]
            loaded = _parse_server_args_cli(
                argv, add_args=add_multimodal_gen_serve_args
            )
            forced = _parse_server_args_cli(
                argv,
                add_args=add_multimodal_gen_serve_args,
                forced_args={"load_diffusion_decoder": True},
            )

        self.assertFalse(loaded.load_diffusion_decoder)
        self.assertTrue(forced.load_diffusion_decoder)

    def test_dynamic_role_qualified_cli_args(self):
        server_args = _parse_server_args_cli(
            [
                "--model-path",
                "/fake",
                "--component-attention-backends.transformer.cross=fa",
            ]
        )

        self.assertEqual(server_args.component_attention_backends, {})
        self.assertEqual(
            server_args.component_attention_backend_roles,
            {"transformer": {"cross": "fa"}},
        )

    def test_resolve_component_backend_by_role_returns_overrides(self):
        args = _from_dict_without_model_resolution(
            {
                "model_path": "/data/my-model",
                "component_attention_backends": {
                    "transformer.self": "sage_attn",
                    "transformer.cross": "fa",
                },
            }
        )

        backend_by_role = args.resolve_component_backend_by_role("transformer")

        self.assertEqual(
            backend_by_role,
            {
                AttentionRole.SELF: AttentionBackendEnum.SAGE_ATTN,
                AttentionRole.CROSS: AttentionBackendEnum.FA,
            },
        )

    def test_resolve_component_backend_by_role_only_returns_configured_roles(self):
        args = _from_dict_without_model_resolution(
            {
                "model_path": "/data/my-model",
                "component_attention_backends": {"transformer.cross": "fa"},
            }
        )

        backend_by_role = args.resolve_component_backend_by_role("transformer")

        self.assertEqual(
            backend_by_role, {AttentionRole.CROSS: AttentionBackendEnum.FA}
        )

    def test_resolve_component_backend_by_role_two_stage_fallback(self):
        args = _from_dict_without_model_resolution(
            {
                "model_path": "/data/my-model",
                "component_attention_backends": {"transformer.cross": "fa"},
            }
        )

        # transformer_2 has no explicit role override, so it inherits the base
        # transformer.cross entry via the two-stage fallback.
        backend_by_role = args.resolve_component_backend_by_role("transformer_2")

        self.assertEqual(
            backend_by_role, {AttentionRole.CROSS: AttentionBackendEnum.FA}
        )

    def test_resolve_component_backend_by_role_prefers_two_stage_override(self):
        args = _from_dict_without_model_resolution(
            {
                "model_path": "/data/my-model",
                "component_attention_backends": {
                    "transformer.cross": "fa",
                    "transformer_2.cross": "torch_sdpa",
                },
            }
        )

        backend_by_role = args.resolve_component_backend_by_role("transformer_2")

        self.assertEqual(
            backend_by_role, {AttentionRole.CROSS: AttentionBackendEnum.TORCH_SDPA}
        )

    def test_layerwise_offload_components_imply_layerwise(self):
        args = _from_dict_without_model_resolution(
            {
                "model_path": "/data/my-model",
                "performance_mode": "manual",
            }
        )
        args.layerwise_offload_components = ["text_encoder", "transformer"]
        args._adjust_layerwise_offload_components()

        self.assertTrue(args.layerwise_offload_components)
        self.assertEqual(
            args.layerwise_offload_components, ["text_encoder", "transformer"]
        )

    def test_dit_layerwise_offload_selects_dit_group(self):
        args = _from_dict_without_model_resolution(
            {
                "model_path": "/data/my-model",
                "performance_mode": "manual",
                "dit_layerwise_offload": True,
            }
        )

        self.assertTrue(args.layerwise_offload_components)
        self.assertEqual(args.layerwise_offload_components, ["dit"])

    def test_dit_layerwise_offload_from_kwargs(self):
        with patch.object(
            PipelineConfig, "from_kwargs", return_value=QwenImagePipelineConfig()
        ):
            args = ServerArgs.from_kwargs(
                model_path="/data/my-model",
                performance_mode="manual",
                dit_layerwise_offload=True,
            )

        self.assertTrue(args.layerwise_offload_components)
        self.assertEqual(args.layerwise_offload_components, ["dit"])

    def test_layerwise_offload_components_normalize_commas(self):
        args = _from_dict_without_model_resolution(
            {
                "model_path": "/data/my-model",
                "performance_mode": "manual",
            }
        )
        args.layerwise_offload_components = ["text-encoder,transformer"]
        args._adjust_layerwise_offload_components()

        self.assertEqual(
            args.layerwise_offload_components, ["text_encoder", "transformer"]
        )

    def test_layerwise_offload_components_normalize_default_group(self):
        args = _from_dict_without_model_resolution(
            {
                "model_path": "/data/my-model",
                "performance_mode": "manual",
            }
        )
        args.layerwise_offload_components = ["default", "text_encoder"]
        args._adjust_layerwise_offload_components()

        self.assertEqual(
            args.layerwise_offload_components,
            ["text_encoder", "image_encoder", "vae"],
        )

    def test_served_model_name_cli_arg(self):
        cases = [
            (
                [
                    "--model-path",
                    "/fake",
                    "--model-id",
                    "Qwen-Image",
                    "--served-model-name",
                    "my-served-name",
                ],
                "my-served-name",
            ),
            (
                ["--model-path", "/fake", "--model-id", "Qwen-Image"],
                "Qwen-Image",
            ),
            (["--model-path", "/fake"], "/fake"),
        ]

        for argv, expected in cases:
            with self.subTest(argv=argv):
                server_args = _parse_server_args_cli(argv)
                self.assertEqual(server_args.served_model_name, expected)

    def test_dit_layerwise_offload_cli_arg(self):
        server_args = _parse_server_args_cli(
            [
                "--model-path",
                "/fake",
                "--performance-mode",
                "manual",
                "--dit-layerwise-offload",
                "true",
            ]
        )

        self.assertTrue(server_args.layerwise_offload_components)
        self.assertEqual(server_args.layerwise_offload_components, ["dit"])

    def test_layerwise_offload_components_cli_args(self):
        server_args = _parse_server_args_cli(
            [
                "--model-path",
                "/fake",
                "--performance-mode",
                "manual",
                "--layerwise-offload-components",
                "transformer",
                "text_encoder",
            ]
        )

        self.assertEqual(
            server_args.layerwise_offload_components, ["transformer", "text_encoder"]
        )

    def test_cpu_offload_components_cli_args(self):
        server_args = _parse_server_args_cli(
            [
                "--model-path",
                "/fake",
                "--performance-mode",
                "manual",
                "--cpu-offload-components",
                "transformer",
                "vae",
            ]
        )

        self.assertEqual(server_args.cpu_offload_components, ["transformer", "vae"])
        self.assertEqual(server_args.residency_mode("transformer"), COMPONENT_OFFLOAD)
        self.assertEqual(server_args.residency_mode("vae"), COMPONENT_OFFLOAD)

    def test_removed_sampling_flags_are_not_component_overrides(self):
        from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams

        parser = _make_cli_parser(SamplingParams.add_cli_args)
        for argv in (
            ["--sr-num-steps", "4"],
            ["--moba-config-path", "a.json"],
            ["--moba-config-path=a.json"],
        ):
            with (
                self.subTest(argv=argv),
                self.assertRaisesRegex(SystemExit, "unrecognized arguments"),
            ):
                args, unknown = parser.parse_known_args(argv)
                ServerArgs.from_cli_args(args, unknown)

    def test_serve_cli_preserves_config_and_dynamic_unknown_args(self):
        from sglang.multimodal_gen.runtime.entrypoints.cli.serve import (
            add_multimodal_gen_serve_args,
        )

        with tempfile.NamedTemporaryFile("w", suffix=".json") as config_file:
            json.dump(
                {
                    "model_path": "/from/config",
                    "num_gpus": 2,
                    "component_weights_paths": {
                        "transformer": "owner/repo/transformer.safetensors"
                    },
                },
                config_file,
            )
            config_file.flush()
            argv = [
                "--config",
                config_file.name,
                "--model-path",
                "/from/cli",
                "--vae-path",
                "/custom/vae",
                "--component-weights-paths.text_encoder",
                "owner/repo/text_encoder.safetensors",
                "--image-encoder-weights-path=/custom/image_encoder.safetensors",
                "--component-quantizations.text_encoder",
                "convrot_int8",
                "--component-quantization-ignored-layers.text_encoder",
                "model.layers.0",
                "lm_head",
                "--transformer-quantization=fp8",
                "--component-attention-backends.transformer",
                "fa3",
            ]

            with patch(
                "sglang.multimodal_gen.registry.get_model_info",
                return_value=None,
            ):
                server_args = _parse_server_args_cli(
                    argv,
                    add_args=add_multimodal_gen_serve_args,
                    prog=("sglang", "serve"),
                )

        self.assertEqual("/from/cli", server_args.model_path)
        self.assertEqual(2, server_args.num_gpus)
        self.assertEqual("/custom/vae", server_args.component_paths["vae"])
        self.assertEqual(
            {
                "transformer": "owner/repo/transformer.safetensors",
                "text_encoder": "owner/repo/text_encoder.safetensors",
                "image_encoder": "/custom/image_encoder.safetensors",
            },
            server_args.component_weights_paths,
        )
        self.assertEqual(
            {"transformer": "fa"},
            server_args.component_attention_backends,
        )
        self.assertEqual(
            {"text_encoder": "convrot_int8", "transformer": "fp8"},
            server_args.component_quantizations,
        )
        self.assertEqual(
            {"text_encoder": ["model.layers.0", "lm_head"]},
            server_args.component_quantization_ignored_layers,
        )

    @staticmethod
    def _run_serve_cli(argv):
        from sglang.multimodal_gen.runtime.entrypoints.cli.serve import (
            add_multimodal_gen_serve_args,
            execute_serve_cmd,
        )

        parser = _make_cli_parser(add_multimodal_gen_serve_args)
        with (
            patch.object(sys, "argv", ["sglang", "serve", *argv]),
            patch.object(
                PipelineConfig, "from_kwargs", return_value=QwenImagePipelineConfig()
            ),
            patch(
                "sglang.multimodal_gen.runtime.entrypoints.cli.serve.dispatch_launch"
            ) as dispatch_launch,
        ):
            args, unknown_args = parser.parse_known_args(argv)
            execute_serve_cmd(args, unknown_args)
        return dispatch_launch.call_args.args[0]

    def test_serve_cli_defaults_warmup_on(self):
        server_args = self._run_serve_cli(["--model-path", "/fake"])
        self.assertEqual(server_args.warmup_mode, "server")
        self.assertFalse(server_args.is_arg_explicitly_set("warmup_mode"))

    def test_serve_cli_preserves_explicit_warmup_mode_off(self):
        server_args = self._run_serve_cli(
            ["--model-path", "/fake", "--warmup-mode", "off"]
        )
        self.assertEqual(server_args.warmup_mode, "off")
        self.assertTrue(server_args.is_arg_explicitly_set("warmup_mode"))

    def test_serve_cli_preserves_config_warmup_mode_off(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json") as config_file:
            json.dump({"model_path": "/fake", "warmup_mode": "off"}, config_file)
            config_file.flush()
            server_args = self._run_serve_cli(["--config", config_file.name])

        self.assertEqual(server_args.warmup_mode, "off")
        self.assertTrue(server_args.is_arg_explicitly_set("warmup_mode"))

    def test_serve_resolves_again_when_a_worker_cannot_import_the_pipeline(self):
        # The serve command resolves the model without importing its pipeline
        # and learns from a worker that the import fails. It must then serve
        # what a launcher that imports the pipeline serves, Diffusers under the
        # auto backend, from the environment it started in.
        from sglang.multimodal_gen import registry
        from sglang.multimodal_gen.runtime.entrypoints.cli.serve import (
            add_multimodal_gen_serve_args,
            execute_serve_cmd,
        )
        from sglang.multimodal_gen.runtime.managers.worker_bootstrap import (
            WorkerPipelineImportError,
        )

        launched = []

        def config_for(kwargs):
            if registry.is_pipeline_import_deferred():
                # as auto-tune sets allocator variables for the model it sized
                os.environ["SGLANG_TEST_RESOLVED_FOR_NATIVE"] = "1"
            model_info = registry.get_model_info(
                kwargs["model_path"], backend=kwargs.get("backend")
            )
            return model_info.pipeline_config_cls()

        def launch(server_args):
            deferred = registry.is_pipeline_import_deferred()
            launched.append(
                (
                    type(server_args.pipeline_config),
                    deferred,
                    "SGLANG_TEST_RESOLVED_FOR_NATIVE" in os.environ,
                )
            )
            if deferred:
                raise WorkerPipelineImportError("as its exit status reports it")

        with tempfile.TemporaryDirectory() as root:
            model_path = os.path.join(root, "models--Qwen--Qwen-Image", "snapshots")
            os.makedirs(os.path.join(model_path, "transformer"))
            os.makedirs(os.path.join(model_path, "vae"))
            with open(os.path.join(model_path, "model_index.json"), "w") as index:
                json.dump(
                    {
                        "_class_name": "QwenImagePipeline",
                        "_diffusers_version": "0.40.0.dev0",
                    },
                    index,
                )
            parser = FlexibleArgumentParser()
            add_multimodal_gen_serve_args(parser)
            argv = ["--model-path", model_path]
            module_name = registry._BUILTIN_MODULES["QwenImagePipeline"]
            with (
                patch.object(sys, "argv", ["sglang", "serve"] + argv),
                patch.dict(os.environ),
                # None in sys.modules makes importing the module raise ImportError.
                patch.dict(sys.modules, {module_name: None}),
                patch.object(registry, "_PIPELINE_REGISTRY", {}),
                patch.object(PipelineConfig, "from_kwargs", side_effect=config_for),
                patch(
                    "sglang.multimodal_gen.runtime.entrypoints.cli.serve.dispatch_launch",
                    side_effect=launch,
                ),
            ):
                args, unknown_args = parser.parse_known_args(argv)
                try:
                    execute_serve_cmd(args, unknown_args)
                finally:
                    registry.get_model_info.cache_clear()

        self.assertEqual(len(launched), 2)
        self.assertEqual(launched[0], (QwenImagePipelineConfig, True, True))
        fallback_config_cls, deferred, native_environ = launched[1]
        self.assertTrue(issubclass(fallback_config_cls, DiffusersGenericPipelineConfig))
        self.assertFalse(deferred)
        self.assertFalse(native_environ)

    def test_retired_warmup_config_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "warmup.*warmup_mode"):
            _from_dict_without_model_resolution(
                {"model_path": "/fake", "warmup": False}
            )

    def test_retired_warmup_kwargs_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "warmup.*warmup_mode"):
            ServerArgs.from_kwargs(model_path="/fake", warmup=False)

    def test_disagg_role_disables_server_warmup(self):
        with patch.object(
            PipelineConfig, "from_kwargs", return_value=QwenImagePipelineConfig()
        ):
            server_args = ServerArgs.from_dict(
                {
                    "model_path": "/fake",
                    "warmup_mode": "server",
                    "disagg_role": "server",
                }
            )

        self.assertEqual(server_args.warmup_mode, "request")


class TestRocmDefaultAttentionBackend(unittest.TestCase):
    def _default_backend(self, *, gfx1151: bool) -> str | None:
        platform = "sglang.multimodal_gen.runtime.platforms.current_platform"
        with (
            patch.object(PipelineConfig, "from_kwargs", return_value=PipelineConfig()),
            mock_cuda_platform(),
            patch(f"{platform}.is_cuda", return_value=False),
            patch(f"{platform}.is_rocm", return_value=True),
            patch(f"{platform}.is_gfx1151", return_value=gfx1151),
        ):
            return ServerArgs.from_dict(
                {"model_path": "/data/my-model"}
            ).attention_backend

    def test_gfx1151_sets_no_global_default(self):
        self.assertIsNone(self._default_backend(gfx1151=True))

    def test_other_rocm_archs_keep_aiter(self):
        self.assertEqual(self._default_backend(gfx1151=False), "aiter")


class TestWarmupModeNormalization(unittest.TestCase):
    """`_adjust_warmup` resolves the canonical warmup mode."""

    def _resolve(
        self,
        *,
        warmup_mode=None,
        warmup_resolutions=None,
        warmup_num_frames=None,
        enable_torch_compile=False,
        enable_breakable_cuda_graph=False,
        disagg_role=None,
    ):
        from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType

        sa = ServerArgs.__new__(ServerArgs)
        sa.warmup_mode = warmup_mode
        sa.warmup_resolutions = warmup_resolutions
        sa.warmup_num_frames = warmup_num_frames
        sa.enable_torch_compile = enable_torch_compile
        sa.enable_breakable_cuda_graph = enable_breakable_cuda_graph
        sa.disagg_role = RoleType.MONOLITHIC if disagg_role is None else disagg_role
        sa._adjust_warmup()
        return sa

    def test_explicit_mode_off_disables_all(self):
        sa = self._resolve(warmup_mode="off")
        self.assertEqual(sa.warmup_mode, "off")

    def test_explicit_mode_request(self):
        sa = self._resolve(warmup_mode="request")
        self.assertEqual(sa.warmup_mode, "request")

    def test_explicit_mode_server(self):
        sa = self._resolve(warmup_mode="server")
        self.assertEqual(sa.warmup_mode, "server")

    def test_resolutions_force_warmup_on(self):
        sa = self._resolve(
            warmup_mode="off",
            warmup_resolutions=["512x512"],
        )
        self.assertEqual(sa.warmup_mode, "request")

    def test_num_frames_forces_warmup_on(self):
        sa = self._resolve(warmup_mode="off", warmup_num_frames=17)
        self.assertEqual(sa.warmup_mode, "request")

    def test_num_frames_must_be_positive(self):
        for num_frames in (0, -1):
            with self.subTest(num_frames=num_frames):
                with self.assertRaisesRegex(ValueError, "positive"):
                    self._resolve(warmup_num_frames=num_frames)

    def test_torch_compile_defaults_to_server_warmup(self):
        sa = self._resolve(enable_torch_compile=True)

        self.assertEqual(sa.warmup_mode, "server")

    def test_torch_compile_respects_explicit_warmup_off(self):
        sa = self._resolve(
            warmup_mode="off",
            enable_torch_compile=True,
        )
        self.assertEqual(sa.warmup_mode, "off")

    def test_torch_compile_uses_server_warmup_for_explicit_resolutions(self):
        sa = self._resolve(
            warmup_resolutions=["1024x1024"],
            enable_torch_compile=True,
        )
        self.assertEqual(sa.warmup_mode, "server")

    def test_breakable_cuda_graph_forces_server_warmup(self):
        sa = self._resolve(enable_breakable_cuda_graph=True)
        self.assertEqual(sa.warmup_mode, "server")

    def test_breakable_cuda_graph_allows_unset_resolutions(self):
        # BCG no longer hard-requires --warmup-resolutions; the model
        # default warmup resolution is captured at warmup instead.
        sa = ServerArgs.__new__(ServerArgs)
        sa.enable_breakable_cuda_graph = True
        sa.warmup_resolutions = None
        sa.bcg_text_buckets = None
        # the resident-DiT guard resolves residency, which a bare stub lacks
        with patch.object(
            ServerArgs, "residency_mode", new=lambda _self, _component: "resident"
        ):
            sa._validate_breakable_cuda_graph()  # must not raise

    def test_flux_bcg_resolves_hub_and_local_checkpoint_warmup(self):
        for model_path, model_id in (
            ("black-forest-labs/FLUX.1-dev", None),
            ("/models/FLUX.1-dev", None),
            ("/cache/models--black-forest-labs--FLUX.1-dev/snapshots/revision", None),
            ("/models/pinned-checkpoint", "black-forest-labs/FLUX.1-dev"),
        ):
            with self.subTest(model_path=model_path, model_id=model_id):
                sa = ServerArgs.__new__(ServerArgs)
                sa.model_path = model_path
                sa.model_id = model_id
                sa.pipeline_class_name = "FluxPipeline"
                sa.pipeline_config = FluxPipelineConfig()
                sa.enable_breakable_cuda_graph = True
                # Resolve native sampling defaults without loading checkpoint
                # metadata for the synthetic local paths in this unit test.
                with patch(
                    "sglang.multimodal_gen.runtime.warmup.request_builder."
                    "get_model_sampling_defaults",
                    return_value=FluxSamplingParams(),
                ):
                    sa._adjust_breakable_cuda_graph_support()
                sa._adjust_warmup()

                self.assertTrue(sa.enable_breakable_cuda_graph)
                self.assertEqual(sa.warmup_resolutions, ["1024x1024"])
                self.assertEqual(sa.warmup_mode, "server")

    def test_bcg_warns_but_stays_enabled_off_the_validated_lists(self):
        for model_path, config in (
            ("black-forest-labs/FLUX.2-dev", Flux2PipelineConfig()),
            ("black-forest-labs/FLUX.1-schnell", FluxPipelineConfig()),
            ("black-forest-labs/FLUX.1-dev", Flux2PipelineConfig()),
        ):
            with self.subTest(model_path=model_path, config=type(config).__name__):
                sa = ServerArgs.__new__(ServerArgs)
                sa.model_path = model_path
                sa.model_id = None
                sa.pipeline_config = config
                sa.enable_breakable_cuda_graph = True
                sa.warmup_resolutions = ["1024x1024"]
                with patch.object(server_args_module.logger, "warning") as warning:
                    sa._adjust_breakable_cuda_graph_support()
                self.assertTrue(sa.enable_breakable_cuda_graph)
                self.assertIn("not validated", warning.call_args[0][0])

    def test_bcg_does_not_warn_for_a_validated_model(self):
        # LTX-2.5 resolves its own config, and a local copy keeps only the repo name.
        for model_path, config in (
            ("black-forest-labs/FLUX.1-dev", FluxPipelineConfig()),
            ("Lightricks/LTX-2.5-Diffusers", LTX25PipelineConfig()),
            ("/models/LongCat-Image", LongCatImagePipelineConfig()),
        ):
            with self.subTest(model_path=model_path):
                sa = ServerArgs.__new__(ServerArgs)
                sa.model_path = model_path
                sa.model_id = None
                sa.pipeline_config = config
                sa.enable_breakable_cuda_graph = True
                sa.warmup_resolutions = ["1024x1024"]
                with patch.object(server_args_module.logger, "warning") as warning:
                    sa._adjust_breakable_cuda_graph_support()
                self.assertTrue(sa.enable_breakable_cuda_graph)
                warning.assert_not_called()

    def test_disagg_role_disables_server_warmup(self):
        from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType

        sa = self._resolve(
            warmup_mode="server",
            disagg_role=RoleType.DENOISER,
        )
        self.assertEqual(sa.warmup_mode, "request")

    def test_torch_compile_server_warmup_disabled_for_disagg_role(self):
        from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType

        sa = self._resolve(enable_torch_compile=True, disagg_role=RoleType.DENOISER)
        self.assertEqual(sa.warmup_mode, "request")

    def test_invalid_mode_raises(self):
        with self.assertRaises(ValueError):
            self._resolve(warmup_mode="bogus")


class TestWarmupImageIsModelValid(unittest.TestCase):
    """The server-warmup placeholder image must be large enough for real pipelines."""

    def test_minimum_warmup_image_is_at_least_64px(self):
        import base64
        import struct

        from sglang.multimodal_gen.runtime.warmup.server import (
            MINIMUM_PICTURE_BASE64_FOR_WARMUP,
        )

        payload = MINIMUM_PICTURE_BASE64_FOR_WARMUP.split(",", 1)[-1]
        raw = base64.b64decode(payload)
        self.assertEqual(raw[:8], b"\x89PNG\r\n\x1a\n")
        # IHDR width/height are the two big-endian uint32 after the chunk header.
        width, height = struct.unpack(">II", raw[16:24])
        self.assertGreaterEqual(width, 64)
        self.assertGreaterEqual(height, 64)


class TestDiffusionModelDetection(unittest.TestCase):
    def test_registered_local_model_path_is_detected_as_diffusion(self):
        with tempfile.TemporaryDirectory() as root:
            model_path = os.path.join(root, "Z-Image-Turbo")
            os.mkdir(model_path)
            self.assertTrue(get_is_diffusion_model(model_path))


class TestMiniMaxH3Routing(unittest.TestCase):
    def test_quantized_fa_preserves_text_encoder_backend(self):
        for components, roles in (
            ({}, {}),
            ({"text_encoder": "fa"}, {}),
            ({}, {"text_encoder": {"self": "fa"}}),
        ):
            with (
                self.subTest(components=components, roles=roles),
                patch.object(current_platform, "is_npu", return_value=True),
            ):
                args = ServerArgs.__new__(ServerArgs)
                args.pipeline_config = MiniMaxH3PipelineConfig()
                args.ring_degree = 1
                args.attention_backend = "fa"
                args.attention_backend_config = {"precision": "fp8"}
                args.component_attention_backends = dict(components)
                args.component_attention_backend_roles = dict(roles)
                args._adjust_attention_backend()
                self.assertEqual(args.component_attention_backends, components)
                self.assertEqual(args.component_attention_backend_roles, roles)

    def _routing_args(self, kwargs):
        # These tests cover ServerArgs routing, not device/backend validation.
        # This helper mocks CUDA; Ascend sparse attention is NPU-only.
        with patch.object(
            MiniMaxH3PipelineConfig, "validate_server_args", return_value=None
        ):
            return _from_dict_without_model_resolution(
                kwargs,
                pipeline_config=MiniMaxH3PipelineConfig(),
            )

    def test_transformer_attention_defaults_text_encoder_to_sdpa(self):
        for backend in ("laser_attn", "ascend_sparse_attn"):
            with self.subTest(backend=backend):
                args = self._routing_args(
                    {
                        "model_path": "/models/MiniMax-H3",
                        "performance_mode": "manual",
                        "attention_backend": backend,
                    }
                )

                self.assertEqual(args.attention_backend, backend)
                self.assertEqual(
                    args.component_attention_backends,
                    {"text_encoder": "torch_sdpa"},
                )
                self.assertIsNone(
                    args.requested_component_attention_backend("text_encoder")
                )

    def test_transformer_attention_preserves_explicit_text_encoder_backend(self):
        for backend in ("laser_attn", "ascend_sparse_attn"):
            with self.subTest(backend=backend):
                args = self._routing_args(
                    {
                        "model_path": "/models/MiniMax-H3",
                        "performance_mode": "manual",
                        "attention_backend": backend,
                        "component_attention_backends": {"text_encoder": "fa"},
                    }
                )

                self.assertEqual(args.attention_backend, backend)
                self.assertEqual(
                    args.component_attention_backends,
                    {"text_encoder": "fa"},
                )
                self.assertEqual(
                    args.requested_component_attention_backend("text_encoder"), "fa"
                )

    def test_ascend_sparse_native_config_is_preserved(self):
        configs = (
            {"sparse_type": "rf_v2", "precision": "bf16", "block_size": 128},
            {"sparse_type": "ada_bsa", "keep_sink": False, "cdf_threshold": 0.9},
            {"sparse_type": "rf_v3", "precision": "mix", "block_size": 128},
            {"sparse_type": "rf_v3", "precision": "mxfp4", "block_size": 256},
            {
                "dense_kwargs": {"precision": "mxfp8", "pre_tokens": 2147483647},
            },
        )
        for config in configs:
            with self.subTest(config=config):
                args = self._routing_args(
                    {
                        "model_path": "/models/MiniMax-H3",
                        "performance_mode": "manual",
                        "attention_backend": "ascend_sparse_attn",
                        "attention_backend_config": config,
                    }
                )
                self.assertEqual(dict(args.attention_backend_config), config)

    def test_component_ascend_sparse_keeps_native_config(self):
        config = {"sparse_type": "rf_v2", "precision": "bf16", "block_size": 256}
        args = self._routing_args(
            {
                "model_path": "/models/MiniMax-H3",
                "performance_mode": "manual",
                "attention_backend": "fa",
                "component_attention_backends": {"transformer": "ascend_sparse_attn"},
                "attention_backend_config": config,
            }
        )
        self.assertEqual(dict(args.attention_backend_config), config)
        self.assertEqual(
            args.component_attention_backends["transformer"], "ascend_sparse_attn"
        )

    def test_ascend_sparse_dense_tail_config_is_preserved(self):
        args = self._routing_args(
            {
                "model_path": "/models/MiniMax-H3",
                "performance_mode": "manual",
                "attention_backend": "ascend_sparse_attn",
                "attention_backend_config": {"skip_last_steps": 3},
            }
        )
        self.assertEqual(args.attention_backend_config["skip_last_steps"], 3)

    def test_ascend_sparse_migration_aliases_are_preserved_for_metadata(self):
        config = {"dense_last_steps": 3, "dense_precision": "fp8"}
        args = self._routing_args(
            {
                "model_path": "/models/MiniMax-H3",
                "performance_mode": "manual",
                "attention_backend": "ascend_sparse_attn",
                "attention_backend_config": config,
            }
        )
        self.assertEqual(dict(args.attention_backend_config), config)

    def test_semantic_variants_map_to_checkpoint_partitions(self):
        self.assertEqual(
            MiniMaxH3Pipeline.model_subfolder_for_variant("fl2va"), "FL2VA"
        )
        self.assertEqual(
            MiniMaxH3Pipeline.model_subfolder_for_variant("ref2va"), "Ref2VA"
        )
        with self.assertRaisesRegex(ValueError, "unsupported MiniMax H3 model variant"):
            MiniMaxH3Pipeline.model_subfolder_for_variant("v2v")

    def test_checkpoint_is_sized_from_the_variant_partition(self):
        # sglang downloads only the partition it loads, so that is what is sized
        config = MiniMaxH3PipelineConfig()
        hub_id = "MiniMaxAI/MiniMax-H3"
        for variant, subfolder, expected in (
            ("fl2va", "custom", "FL2VA"),
            (None, "custom", "custom"),
            ("v2v", "custom", "custom"),
            (None, None, "FL2VA"),
        ):
            with self.subTest(variant=variant, subfolder=subfolder):
                args = SimpleNamespace(
                    model_variant=variant, model_subfolder=subfolder, model_path=hub_id
                )
                self.assertEqual(config.checkpoint_subfolder(args), expected)
        with tempfile.TemporaryDirectory() as root:
            open(os.path.join(root, "model_index.json"), "w").close()
            args = SimpleNamespace(
                model_variant=None, model_subfolder=None, model_path=root
            )
            self.assertIsNone(config.checkpoint_subfolder(args))

    @staticmethod
    def _h3_pipeline_config_pairs():
        from sglang.multimodal_gen.configs.pipeline_configs.minimax_h3 import (
            FastH3OmniPipelineConfig,
            PiH3PipelineConfig,
            PikaH3FlexPipelineConfig,
        )
        from sglang.multimodal_gen.configs.pipeline_configs.minimax_h3_image import (
            MiniMaxH3ImagePipelineConfig,
        )
        from sglang.multimodal_gen.runtime.pipelines.minimax_h3_pipeline import (
            FastH3Pipeline,
            MiniMaxH3ImagePipeline,
            PiH3Pipeline,
            PikaH3FlexPipeline,
        )
        from sglang.multimodal_gen.runtime.pipelines.minimax_h3_vdn_pipeline import (
            VDNH3Pipeline,
        )

        return (
            (MiniMaxH3Pipeline, MiniMaxH3PipelineConfig),
            (FastH3Pipeline, FastH3PipelineConfig),
            (FastH3Pipeline, FastH3OmniPipelineConfig),
            (PikaH3FlexPipeline, PikaH3FlexPipelineConfig),
            (PiH3Pipeline, PiH3PipelineConfig),
            (VDNH3Pipeline, VDNH3PipelineConfig),
            (MiniMaxH3ImagePipeline, MiniMaxH3ImagePipelineConfig),
        )

    def test_each_h3_config_sizes_the_partition_its_pipeline_loads(self):
        # auto-tune sizes the checkpoint from the config so that the launcher
        # does not import the pipeline; the answer must be the pipeline's own
        pairs = self._h3_pipeline_config_pairs()
        variants = (None, "", "fl2va", "Ref2VA", "hybrid", "fl2va+ref2va")
        variants += ("2step", "4step_vae", "v2v")
        with tempfile.TemporaryDirectory() as root:
            open(os.path.join(root, "model_index.json"), "w").close()
            for (pipeline, config_cls), variant, subfolder, path in itertools.product(
                pairs, variants, (None, "custom"), ("MiniMaxAI/MiniMax-H3", root)
            ):
                args = SimpleNamespace(
                    model_variant=variant, model_subfolder=subfolder, model_path=path
                )
                try:
                    expected = pipeline.resolve_model_subfolder(args, path)
                except ValueError:
                    expected = subfolder
                with self.subTest(
                    pipeline=pipeline.__name__, variant=variant, subfolder=subfolder
                ):
                    self.assertEqual(config_cls().checkpoint_subfolder(args), expected)

    def test_a_pipeline_with_a_partition_rule_has_a_config_that_states_it(self):
        # Every other pipeline loads --model-subfolder, which is what the base
        # config answers. One that sets a default partition or its own rule must
        # be compared with its config in the test above.
        from sglang.multimodal_gen import registry
        from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
            ComposedPipelineBase,
        )

        registry._discover_and_register_pipelines()
        base_rule = ComposedPipelineBase.resolve_model_subfolder.__func__
        compared = {pipeline for pipeline, _ in self._h3_pipeline_config_pairs()}
        builtin = [
            cls
            for cls in registry._PIPELINE_REGISTRY.values()
            if cls.__module__.startswith("sglang.multimodal_gen.runtime.pipelines.")
        ]
        self.assertGreater(len(builtin), 50)
        for cls in builtin:
            if (
                cls.resolve_model_subfolder.__func__ is base_rule
                and cls.default_model_subfolder is None
            ):
                continue
            with self.subTest(pipeline=cls.__name__):
                self.assertIn(cls, compared)

    def test_modelscope_id_resolves_to_the_huggingface_config(self):
        expected = _get_config_info("MiniMaxAI/MiniMax-H3")
        actual = _get_config_info("MiniMax/MiniMax-H3")
        self.assertIsNotNone(expected)
        self.assertIs(actual, expected)
        self.assertEqual(
            get_non_diffusers_pipeline_name("MiniMax/MiniMax-H3"),
            "MiniMaxH3Pipeline",
        )
        self.assertEqual(
            get_non_diffusers_pipeline_name("/models/MiniMax-H3"),
            "MiniMaxH3Pipeline",
        )


class TestOffloadDefaults(_CudaPlatformTestCase):
    def _assert_offload(
        self,
        args,
        *,
        layerwise=_UNSET,
        residency: dict[str, str] | None = None,
        **attrs,
    ):
        for name, value in attrs.items():
            self.assertEqual(getattr(args, name), value, name)
        if layerwise is not _UNSET:
            self.assertEqual(args.layerwise_offload_components, layerwise)
        for component, mode in (residency or {}).items():
            self.assertEqual(args.residency_mode(component), mode, component)

    def _from_dict_with_pipeline_config(
        self,
        pipeline_config,
        *,
        memory_gb=80,
        available_memory_gb=None,
        dit_parameter_count=None,
        checkpoint_sizes=None,
        is_cuda=True,
        device_name="Test CUDA",
        kwargs=None,
    ):
        with (
            mock_cuda_platform(
                memory_gb=memory_gb, available_memory_gb=available_memory_gb
            ),
            patch.object(PipelineConfig, "from_kwargs", return_value=pipeline_config),
            patch(
                "sglang.multimodal_gen.runtime.server_args.auto_tune.dit_parameter_count",
                (
                    dit_parameter_count
                    if isinstance(dit_parameter_count, Mock)
                    else Mock(return_value=dit_parameter_count)
                ),
            ),
            patch(
                "sglang.multimodal_gen.runtime.server_args.auto_tune.checkpoint_component_sizes",
                (
                    checkpoint_sizes
                    if isinstance(checkpoint_sizes, Mock)
                    else Mock(return_value=checkpoint_sizes)
                ),
            ),
            patch(
                "sglang.multimodal_gen.runtime.platforms.current_platform.is_cuda",
                return_value=is_cuda,
            ),
            patch.object(current_platform, "get_device_name", return_value=device_name),
            patch(
                "sglang.multimodal_gen.runtime.server_args.auto_tune._device_capacity_gb",
                return_value=memory_gb,
            ),
        ):
            return ServerArgs.from_dict({"model_path": "/fake", **(kwargs or {})})

    def _qwen_image_args(self, **kwargs):
        return self._from_dict_with_pipeline_config(QwenImagePipelineConfig(), **kwargs)

    def _from_dict_with_task_type(
        self,
        task_type,
        *,
        memory_gb=80,
        kwargs=None,
    ):
        pipeline_config = PipelineConfig()
        pipeline_config.task_type = task_type
        with (
            patch.object(PipelineConfig, "from_kwargs", return_value=pipeline_config),
            mock_cuda_platform(memory_gb=memory_gb),
        ):
            return ServerArgs.from_dict({"model_path": "/fake", **(kwargs or {})})

    def test_vae_cpu_offload_defaults_false_for_video_generation(self):
        args = self._from_dict_with_task_type(ModelTaskType.T2V)

        self.assertFalse(args.vae_cpu_offload)

    def test_cpu_offload_components_preserves_model_index_names(self):
        args = self._from_dict_with_task_type(
            ModelTaskType.T2V,
            kwargs={
                "performance_mode": "manual",
                "cpu_offload_components": [
                    "transformer_2",
                    "audio_vae",
                    "connectors",
                ],
            },
        )

        self.assertEqual(
            args.cpu_offload_components,
            ["transformer_2", "audio_vae", "connectors"],
        )
        self.assertTrue(args.should_cpu_offload_component("transformer_2"))
        self.assertTrue(args.should_cpu_offload_component("audio_vae"))
        self.assertTrue(args.should_cpu_offload_component("connectors"))
        self.assertEqual(args.residency_mode("transformer"), RESIDENT)
        self.assertEqual(args.residency_mode("vae"), RESIDENT)

    def test_cpu_offload_components_all_matches_dynamic_components(self):
        args = self._from_dict_with_task_type(
            ModelTaskType.T2V,
            kwargs={
                "performance_mode": "manual",
                "cpu_offload_components": ["all"],
            },
        )

        self.assertEqual(args.cpu_offload_components, ["all"])
        self.assertTrue(args.should_cpu_offload_component("transformer_2"))
        self.assertTrue(args.should_cpu_offload_component("connectors"))

    def test_cpu_offload_components_none_disables_all_legacy_flags(self):
        args = self._from_dict_with_task_type(
            ModelTaskType.T2V,
            kwargs={
                "performance_mode": "manual",
                "cpu_offload_components": ["none"],
            },
        )

        self.assertEqual(args.cpu_offload_components, [])
        self.assertEqual(args.residency_mode("transformer"), RESIDENT)
        self.assertEqual(args.residency_mode("text_encoder"), RESIDENT)
        self.assertEqual(args.residency_mode("image_encoder"), RESIDENT)
        self.assertEqual(args.residency_mode("vae"), RESIDENT)

        with self.assertRaisesRegex(ValueError, "cannot be combined"):
            self._from_dict_with_task_type(
                ModelTaskType.T2V,
                kwargs={"cpu_offload_components": ["none", "vae"]},
            )

    def test_cpu_offload_components_can_mix_with_legacy_flags(self):
        args = self._from_dict_with_task_type(
            ModelTaskType.T2V,
            kwargs={
                "performance_mode": "manual",
                "cpu_offload_components": ["vae"],
                "dit_cpu_offload": True,
                "text_encoder_cpu_offload": False,
            },
        )

        self.assertEqual(args.residency_mode("vae"), COMPONENT_OFFLOAD)
        self.assertEqual(args.residency_mode("transformer"), COMPONENT_OFFLOAD)
        self.assertEqual(args.residency_mode("text_encoder"), RESIDENT)

    def test_legacy_component_cpu_offload_flags_remain_supported(self):
        cases = (
            ("dit_cpu_offload", "transformer_2"),
            ("text_encoder_cpu_offload", "text_encoder_3"),
            ("image_encoder_cpu_offload", "image_encoder"),
            ("vae_cpu_offload", "audio_vae"),
        )
        for flag_name, component_name in cases:
            with self.subTest(flag_name=flag_name, enabled=True):
                args = self._from_dict_with_task_type(
                    ModelTaskType.T2V,
                    kwargs={"performance_mode": "manual", flag_name: True},
                )
                self.assertEqual(args.residency_mode(component_name), COMPONENT_OFFLOAD)
            with self.subTest(flag_name=flag_name, enabled=False):
                args = self._from_dict_with_task_type(
                    ModelTaskType.T2V,
                    kwargs={"performance_mode": "manual", flag_name: False},
                )
                self.assertEqual(args.residency_mode(component_name), RESIDENT)

    def test_component_residency_normalizes_assignments(self):
        self.assertEqual(
            normalize_component_residency(
                [
                    "all=resident,dit=layerwise_offload",
                    "transformer_2=component-offload",
                ]
            ),
            {
                "all": RESIDENT,
                "dit": LAYERWISE_OFFLOAD,
                "transformer_2": COMPONENT_OFFLOAD,
            },
        )
        with self.assertRaisesRegex(ValueError, "COMPONENT=MODE"):
            normalize_component_residency(["dit"])
        with self.assertRaisesRegex(ValueError, "Invalid component residency mode"):
            normalize_component_residency(["dit=cpu"])

    def test_snapshot_offload_is_explicit_and_uses_cpu_load_policy(self):
        args = self._from_dict_with_task_type(
            ModelTaskType.T2V,
            kwargs={
                "performance_mode": "manual",
                "component_residency": ["vae=snapshot_offload", "dit=resident"],
                "vae_cpu_offload": False,
                "use_fsdp_inference": True,
            },
        )
        self.assertEqual(args.residency_mode("video_vae"), SNAPSHOT_OFFLOAD)
        self.assertTrue(args.should_cpu_offload_component("video_vae"))
        self.assertTrue(args.should_start_component_on_cpu("video_vae"))
        self.assertFalse(args.should_use_fsdp_for_component("video_vae"))
        self.assertEqual(args.residency_mode("transformer"), RESIDENT)
        self.assertTrue(args.should_use_fsdp_for_component("transformer"))
        self.assertEqual(
            resolve_component_residency_mode(
                "video_vae",
                normalize_component_residency(
                    "vae=snapshot-offload,video_vae=resident"
                ),
            ),
            RESIDENT,
        )

    def test_snapshot_offload_rejects_shared_memory_and_captured_dit(self):
        with patch.object(
            current_platform, "device_shares_host_memory", return_value=True
        ):
            with self.assertRaisesRegex(ValueError, "separate host and device memory"):
                self._from_dict_with_task_type(
                    ModelTaskType.T2V,
                    kwargs={"component_residency": ["vae=snapshot-offload"]},
                )
        with self.assertRaisesRegex(ValueError, "weight addresses change"):
            self._from_dict_with_task_type(
                ModelTaskType.T2V,
                kwargs={
                    "component_residency": ["dit=snapshot-offload"],
                    "enable_breakable_cuda_graph": True,
                },
            )

    def test_component_residency_resolves_exact_group_and_all_precedence(self):
        assignments = normalize_component_residency(
            [
                "all=component-offload",
                "dit=layerwise-offload",
                "transformer_2=resident",
                "connectors=resident",
            ]
        )

        self.assertEqual(
            resolve_component_residency_mode("transformer", assignments),
            LAYERWISE_OFFLOAD,
        )
        self.assertEqual(
            resolve_component_residency_mode("transformer_2", assignments),
            RESIDENT,
        )
        self.assertEqual(
            resolve_component_residency_mode("text_encoder_2", assignments),
            COMPONENT_OFFLOAD,
        )
        self.assertEqual(
            resolve_component_residency_mode("connectors", assignments), RESIDENT
        )

    def test_component_residency_groups_exclude_legacy_helpers(self):
        assignments = normalize_component_residency(
            ["dit=component-offload", "vae=component-offload"]
        )

        for component_name in (
            "connectors",
            "dual_tower_bridge",
            "vision_language_encoder",
            "condition_image_encoder",
            "sound_tokenizer",
            "spatial_upsampler",
            "vocoder",
        ):
            with self.subTest(component_name=component_name):
                self.assertIsNone(
                    resolve_component_residency_mode(component_name, assignments)
                )

    def test_component_residency_groups_include_native_texture_models(self):
        assignments = normalize_component_residency(
            ["dit=layerwise-offload", "vae=component-offload"]
        )

        for component_name in ("paint_transformer", "delight_transformer"):
            with self.subTest(component_name=component_name):
                self.assertEqual(
                    resolve_component_residency_mode(component_name, assignments),
                    LAYERWISE_OFFLOAD,
                )
        for component_name in ("paint_vae", "delight_vae"):
            with self.subTest(component_name=component_name):
                self.assertEqual(
                    resolve_component_residency_mode(component_name, assignments),
                    COMPONENT_OFFLOAD,
                )

    def test_component_residency_overrides_matching_legacy_flags_only(self):
        args = self._from_dict_with_task_type(
            ModelTaskType.T2V,
            kwargs={
                "performance_mode": "manual",
                "component_residency": ["dit=resident"],
                "dit_cpu_offload": True,
                "text_encoder_cpu_offload": True,
            },
        )

        self.assertEqual(args.residency_mode("transformer"), RESIDENT)
        self.assertEqual(args.residency_mode("text_encoder"), COMPONENT_OFFLOAD)
        self.assertTrue(args.dit_cpu_offload)
        self.assertTrue(args.text_encoder_cpu_offload)

    def test_numa_node_must_cover_every_local_gpu(self):
        with self.assertRaisesRegex(ValueError, "--numa-node needs one node per"):
            self._qwen_image_args(
                kwargs={
                    "model_path": "Qwen/Qwen-Image",
                    "num_gpus": 2,
                    "numa_node": [0],
                }
            )

    def test_explicit_false_layerwise_keeps_dit_resident(self):
        args = self._qwen_image_args(
            kwargs={"model_path": "Qwen/Qwen-Image", "dit_layerwise_offload": False}
        )

        self.assertEqual(args.residency_mode("transformer"), RESIDENT)

    def test_explicit_false_layerwise_preserves_other_explicit_dit_mode(self):
        for kwargs, expected_mode in (
            (
                {
                    "dit_layerwise_offload": False,
                    "dit_cpu_offload": True,
                },
                COMPONENT_OFFLOAD,
            ),
            (
                {
                    "dit_layerwise_offload": False,
                    "layerwise_offload_components": ["dit"],
                },
                LAYERWISE_OFFLOAD,
            ),
        ):
            with self.subTest(expected_mode=expected_mode):
                args = self._qwen_image_args(
                    kwargs={"model_path": "Qwen/Qwen-Image", **kwargs}
                )
                self.assertEqual(args.residency_mode("transformer"), expected_mode)

    def test_exact_canonical_residency_preserves_unmatched_legacy_dit_scope(self):
        args = self._qwen_image_args(
            kwargs={
                "model_path": "Qwen/Qwen-Image",
                "component_residency": ["transformer=resident"],
                "dit_layerwise_offload": False,
                "dit_cpu_offload": True,
            }
        )

        self.assertEqual(args.residency_mode("transformer"), RESIDENT)
        self.assertEqual(args.residency_mode("transformer_2"), COMPONENT_OFFLOAD)
        self.assertEqual(args.residency_mode("connectors"), COMPONENT_OFFLOAD)

    def test_explicit_layerwise_takes_precedence_over_legacy_cpu_offload(self):
        args = self._qwen_image_args(
            kwargs={
                "model_path": "Qwen/Qwen-Image",
                "performance_mode": "manual",
                "dit_cpu_offload": True,
                "dit_layerwise_offload": True,
            }
        )

        self.assertTrue(args.dit_cpu_offload)
        self.assertEqual(args.residency_mode("transformer"), LAYERWISE_OFFLOAD)
        self.assertEqual(args.residency_mode("connectors"), COMPONENT_OFFLOAD)

    def test_component_residency_overrides_only_matching_legacy_components(self):
        args = self._from_dict_with_task_type(
            ModelTaskType.T2V,
            kwargs={
                "performance_mode": "manual",
                "component_residency": ["text_encoder=resident"],
                "dit_cpu_offload": True,
                "text_encoder_cpu_offload": True,
                "image_encoder_cpu_offload": True,
                "vae_cpu_offload": True,
            },
        )

        self.assertEqual(args.residency_mode("text_encoder"), RESIDENT)
        self.assertEqual(args.residency_mode("transformer"), COMPONENT_OFFLOAD)
        self.assertEqual(args.residency_mode("image_encoder"), COMPONENT_OFFLOAD)
        self.assertEqual(args.residency_mode("vae"), COMPONENT_OFFLOAD)

    def test_component_residency_fsdp_decision_is_component_scoped(self):
        args = self._from_dict_with_task_type(
            ModelTaskType.T2V,
            kwargs={
                "performance_mode": "manual",
                "use_fsdp_inference": True,
                "component_residency": [
                    "transformer=layerwise-offload",
                    "text_encoder=resident",
                ],
            },
        )

        self.assertFalse(args.should_use_fsdp_for_component("transformer"))
        self.assertTrue(args.should_use_fsdp_for_component("text_encoder"))

        args.disable_fsdp_for_component("text_encoder")
        self.assertFalse(args.should_use_fsdp_for_component("text_encoder"))

    def test_resident_requirement_rejects_every_explicit_offload_surface(self):
        cases = (
            {"component_residency": ["text_encoder=component-offload"]},
            {"component_residency": ["text_encoder=layerwise-offload"]},
            {"cpu_offload_components": ["text_encoder"]},
            {"text_encoder_cpu_offload": True},
            {"layerwise_offload_components": ["text_encoder"]},
        )
        for kwargs in cases:
            with self.subTest(kwargs=kwargs):
                args = self._from_dict_with_task_type(
                    ModelTaskType.T2V,
                    kwargs={"performance_mode": "manual", **kwargs},
                )

                with self.assertRaisesRegex(ValueError, "explicit residency option"):
                    args.require_component_resident(
                        "text_encoder", feature_name="test backend"
                    )

    def test_resident_requirement_can_override_automatic_placement(self):
        args = self._from_dict_with_task_type(ModelTaskType.T2V, memory_gb=16)
        self.assertIsNone(args.explicit_residency_mode("text_encoder"))
        self.assertNotEqual(args.residency_mode("text_encoder"), RESIDENT)

        args.require_component_resident("text_encoder", feature_name="test backend")

        self.assertEqual(args.residency_mode("text_encoder"), RESIDENT)

    def test_diffusers_component_residency_is_pipeline_wide(self):
        self.assertFalse(resolve_diffusers_pipeline_offload({"all": RESIDENT}))
        self.assertTrue(resolve_diffusers_pipeline_offload({"all": COMPONENT_OFFLOAD}))
        with self.assertRaisesRegex(ValueError, "pipeline-wide"):
            resolve_diffusers_pipeline_offload({"dit": COMPONENT_OFFLOAD})
        with self.assertRaisesRegex(ValueError, "native SGLang backend"):
            resolve_diffusers_pipeline_offload({"all": LAYERWISE_OFFLOAD})
        with self.assertRaisesRegex(ValueError, "native SGLang backend"):
            resolve_diffusers_pipeline_offload({"all": SNAPSHOT_OFFLOAD})

    def test_memory_mode_layerwise_offloads_vae_on_low_memory_gpu(self):
        args = self._from_dict_with_task_type(
            ModelTaskType.T2V,
            memory_gb=16,
            kwargs={"performance_mode": "memory"},
        )

        self.assertFalse(args.vae_cpu_offload)
        self.assertTrue(args.dit_cpu_offload)
        self.assertFalse(args.text_encoder_cpu_offload)
        self.assertFalse(args.image_encoder_cpu_offload)
        self.assertEqual(
            args.layerwise_offload_components,
            ["text_encoder", "image_encoder", "vae"],
        )
        self.assertEqual(args.residency_mode("vae"), LAYERWISE_OFFLOAD)

    def test_memory_mode_preserves_explicit_vae_residency(self):
        for kwargs, expected_mode in (
            ({"component_residency": ["vae=resident"]}, RESIDENT),
            ({"vae_cpu_offload": True}, COMPONENT_OFFLOAD),
        ):
            with self.subTest(expected_mode=expected_mode):
                args = self._from_dict_with_task_type(
                    ModelTaskType.T2V,
                    memory_gb=16,
                    kwargs={"performance_mode": "memory", **kwargs},
                )

                self.assertNotIn("vae", args.layerwise_offload_components or [])
                self.assertEqual(args.residency_mode("vae"), expected_mode)

    def test_explicit_vae_cpu_offload_true_is_preserved_by_default_layerwise(
        self,
    ):
        args = self._from_dict_with_task_type(
            ModelTaskType.T2V,
            kwargs={"vae_cpu_offload": True},
        )

        self.assertTrue(args.vae_cpu_offload)
        self.assertEqual(
            args.layerwise_offload_components, ["text_encoder", "image_encoder"]
        )

    def test_explicit_component_resident_is_preserved_by_default_layerwise(self):
        args = self._from_dict_with_task_type(
            ModelTaskType.T2V,
            kwargs={"text_encoder_cpu_offload": False},
        )

        self.assertFalse(args.text_encoder_cpu_offload)
        self.assertEqual(args.layerwise_offload_components, ["image_encoder", "vae"])

    def test_layerwise_components_override_matching_cpu_offload_modes(self):
        args = self._from_dict_with_task_type(
            ModelTaskType.T2V,
            memory_gb=16,
            kwargs={
                "performance_mode": "manual",
                "dit_cpu_offload": True,
                "text_encoder_cpu_offload": True,
                "image_encoder_cpu_offload": True,
                "vae_cpu_offload": True,
                "layerwise_offload_components": [
                    "text_encoder",
                    "image_encoder",
                    "video_dit",
                    "vae",
                ],
            },
        )

        self.assertTrue(args.layerwise_offload_components)
        self.assertTrue(args.dit_cpu_offload)
        self.assertFalse(args.text_encoder_cpu_offload)
        self.assertFalse(args.image_encoder_cpu_offload)
        self.assertFalse(args.vae_cpu_offload)
        for component_name in (
            "text_encoder",
            "image_encoder",
            "video_dit",
            "vae",
        ):
            self.assertEqual(args.residency_mode(component_name), LAYERWISE_OFFLOAD)

    def test_legacy_layerwise_wins_over_component_offload(self):
        """Each component resolves to one mode under mixed legacy flags."""
        args = self._from_dict_with_task_type(
            ModelTaskType.T2I,
            memory_gb=32,
            kwargs={
                "dit_cpu_offload": True,
                "dit_layerwise_offload": True,
            },
        )

        self.assertTrue(args.dit_cpu_offload)
        self.assertTrue(args.dit_layerwise_offload)
        self.assertEqual(args.layerwise_offload_components, ["dit"])
        self.assertEqual(args.residency_mode("transformer"), LAYERWISE_OFFLOAD)
        self.assertEqual(args.residency_mode("connectors"), COMPONENT_OFFLOAD)

    def test_explicit_layerwise_false_keeps_independent_auto_residency(self):
        args = self._qwen_image_args(
            kwargs={"performance_mode": "auto", "dit_layerwise_offload": False}
        )

        self.assertFalse(args.dit_layerwise_offload)
        self.assertFalse(args.dit_cpu_offload)
        self.assertEqual(args.residency_mode("transformer"), RESIDENT)

    def test_explicit_dit_cpu_offload_is_preserved_by_auto_residency(self):
        args = self._qwen_image_args(
            kwargs={
                "performance_mode": "auto",
                "dit_layerwise_offload": False,
                "dit_cpu_offload": True,
            }
        )

        self.assertFalse(args.dit_layerwise_offload)
        self.assertTrue(args.dit_cpu_offload)
        self.assertEqual(args.residency_mode("transformer"), COMPONENT_OFFLOAD)

    def test_explicit_layerwise_true_wins_over_auto_component_offload(self):
        args = self._qwen_image_args(
            kwargs={"performance_mode": "auto", "dit_layerwise_offload": True}
        )

        self.assertTrue(args.dit_layerwise_offload)
        self.assertTrue(args.dit_cpu_offload)
        self.assertEqual(args.residency_mode("transformer"), LAYERWISE_OFFLOAD)

    def test_explicit_vae_cpu_offload_is_preserved_by_auto_residency(self):
        args = self._qwen_image_args(
            kwargs={
                "performance_mode": "auto",
                "dit_layerwise_offload": False,
                "vae_cpu_offload": True,
            }
        )

        self.assertFalse(args.dit_cpu_offload)
        self.assertTrue(args.vae_cpu_offload)

    def test_explicit_cpu_offload_components_are_preserved_by_auto_residency(self):
        args = self._qwen_image_args(
            kwargs={
                "performance_mode": "auto",
                "cpu_offload_components": ["dit", "vae"],
            }
        )

        self.assertEqual(args.residency_mode("transformer"), COMPONENT_OFFLOAD)
        self.assertEqual(args.residency_mode("vae"), COMPONENT_OFFLOAD)

    def test_cpu_offload_component_selector_keeps_unmatched_auto_defaults(self):
        args = self._qwen_image_args(
            kwargs={"performance_mode": "auto", "cpu_offload_components": ["vae"]}
        )

        self.assertEqual(args.residency_mode("vae"), COMPONENT_OFFLOAD)
        self.assertEqual(args.residency_mode("transformer"), RESIDENT)
        self.assertEqual(args.residency_mode("text_encoder"), LAYERWISE_OFFLOAD)

    def test_explicit_dit_layerwise_component_wins_over_auto_residency(self):
        args = self._qwen_image_args(
            kwargs={"performance_mode": "auto", "layerwise_offload_components": ["dit"]}
        )

        self.assertTrue(args.dit_cpu_offload)
        self.assertEqual(args.layerwise_offload_components, ["dit"])
        self.assertEqual(args.residency_mode("transformer"), LAYERWISE_OFFLOAD)

    def test_server_no_warmup_and_realtime_keep_high_memory_residency_fallback(self):
        """Auto calibration refines the model's threshold placement without
        lowering startup defaults for server warmup, no-warmup, or realtime."""
        for warmup_mode in ("server", "off"):
            with self.subTest(model="cosmos3", warmup_mode=warmup_mode):
                args = self._from_dict_with_pipeline_config(
                    Cosmos3Config(),
                    memory_gb=140,
                    kwargs={"performance_mode": "auto", "warmup_mode": warmup_mode},
                )
                self.assertEqual(args.residency_mode("transformer"), RESIDENT)
                self.assertEqual(args.residency_mode("vae"), RESIDENT)

        realtime_args = self._from_dict_with_pipeline_config(
            SanaWMRealtimeConfig(),
            memory_gb=140,
            kwargs={"performance_mode": "auto", "warmup_mode": "server"},
        )
        self.assertEqual(realtime_args.residency_mode("transformer"), RESIDENT)

    def test_cosmos3_resident_threshold_follows_checkpoint_size(self):
        def threshold(**kwargs):
            deployment = Cosmos3Config(**kwargs).get_model_deployment_config()
            return deployment.keep_resident_min_available_gb

        nano = threshold(model_path="nvidia/Cosmos3-Nano")
        self.assertEqual(
            threshold(model_path="/models/custom-checkpoint", is_nano=True), nano
        )
        self.assertGreater(threshold(model_path="nvidia/Cosmos3-Super"), nano)

    def test_auto_cfg_parallel_degree_falls_back_to_two(self):
        deployment = LTX2PipelineConfig().get_model_deployment_config()
        self.assertEqual(deployment.get_auto_cfg_parallel_degree(4), 1)
        self.assertEqual(deployment.get_auto_cfg_parallel_degree(2), 2)

    def test_longlive_residency_scales_with_available_memory(self):
        high_memory_args = self._from_dict_with_pipeline_config(
            LongLive2T2VConfig(),
            memory_gb=80,
            kwargs={"performance_mode": "auto"},
        )
        high_memory_offload = high_memory_args.layerwise_offload_components or []
        self.assertNotIn("text_encoder", high_memory_offload)
        self.assertNotIn("vae", high_memory_offload)

        constrained_args = self._from_dict_with_pipeline_config(
            LongLive2T2VConfig(),
            memory_gb=50,
            kwargs={"performance_mode": "auto"},
        )
        constrained_offload = constrained_args.layerwise_offload_components or []
        self.assertIn("text_encoder", constrained_offload)
        self.assertIn("vae", constrained_offload)

    def test_qwen_ar_generation_residency_scales_with_available_memory(self):
        pipeline_configs = (
            QwenImageLayeredPipelineConfig(),
            LongCatImagePipelineConfig(),
        )

        for pipeline_config in pipeline_configs:
            high_memory_args = self._from_dict_with_pipeline_config(
                pipeline_config,
                memory_gb=80,
                kwargs={"performance_mode": "auto"},
            )
            self.assertNotIn(
                "text_encoder", high_memory_args.layerwise_offload_components or []
            )
            self.assertFalse(high_memory_args.text_encoder_cpu_offload)

            constrained_args = self._from_dict_with_pipeline_config(
                pipeline_config,
                memory_gb=60,
                kwargs={"performance_mode": "auto"},
            )
            self.assertIn(
                "text_encoder", constrained_args.layerwise_offload_components or []
            )

    def test_auto_multi_gpu_sana_wm_prefers_fsdp_and_cfg_parallel(self):
        args = self._from_dict_with_pipeline_config(
            SanaWMPipelineConfig(),
            kwargs={
                "model_path": "Efficient-Large-Model/SANA-WM_bidirectional",
                "num_gpus": 2,
                "performance_mode": "auto",
            },
        )

        self.assertTrue(args.use_fsdp_inference)
        self.assertTrue(args.enable_cfg_parallel)

    def test_cache_dit_rejects_explicit_fsdp(self):
        with patch.dict(os.environ, {"SGLANG_CACHE_DIT_ENABLED": "true"}):
            with self.assertRaisesRegex(ValueError, "FSDP inference"):
                self._from_dict_with_pipeline_config(
                    SanaWMPipelineConfig(),
                    kwargs={
                        "model_path": "Efficient-Large-Model/SANA-WM_bidirectional",
                        "num_gpus": 2,
                        "use_fsdp_inference": True,
                    },
                )

    def test_cache_dit_auto_disables_implicit_fsdp(self):
        with patch.dict(os.environ, {"SGLANG_CACHE_DIT_ENABLED": "true"}):
            args = self._from_dict_with_pipeline_config(
                SanaWMPipelineConfig(),
                kwargs={
                    "model_path": "Efficient-Large-Model/SANA-WM_bidirectional",
                    "num_gpus": 2,
                    "performance_mode": "auto",
                },
            )

        self.assertFalse(args.use_fsdp_inference)
        self.assertTrue(args.enable_cfg_parallel)

    def test_orthogonal_fsdp_domain_defaults_and_validation(self):
        # TP=2 x SP=2 and DP=2 x SP=2 each leave a 2-rank intra-replica non-TP domain.
        for kwargs in (
            {
                "num_gpus": 4,
                "tp_size": 2,
                "sp_degree": 2,
                "enable_cfg_parallel": False,
                "use_fsdp_inference": True,
            },
            {
                "num_gpus": 4,
                "dp_size": 2,
                "sp_degree": 2,
                "enable_cfg_parallel": False,
                "use_fsdp_inference": True,
            },
        ):
            with self.subTest(valid=kwargs):
                args = self._from_dict_with_pipeline_config(
                    WanT2V480PConfig(), kwargs={"model_path": "/fake", **kwargs}
                )
                self.assertEqual(args.hsdp_shard_dim, 2)
                self.assertFalse(args.dit_cpu_offload)

        # HSDP split inside a 4-rank non-TP domain (TP=2 x SP=2 x CFG=2 on 8 GPUs).
        hsdp = self._from_dict_with_pipeline_config(
            WanT2V480PConfig(),
            kwargs={
                "model_path": "/fake",
                "num_gpus": 8,
                "tp_size": 2,
                "sp_degree": 2,
                "cfg_parallel_degree": 2,
                "hsdp_replicate_dim": 2,
                "use_fsdp_inference": True,
            },
        )
        self.assertEqual(hsdp.hsdp_shard_dim, 2)

        # Pure TP leaves no redundant same-(dp, pp, tp) ranks to FSDP-shard, and
        # hsdp_shard_dim must never exceed sp_degree * cfg_parallel_degree.
        for invalid in (
            {
                "num_gpus": 2,
                "tp_size": 2,
                "enable_cfg_parallel": False,
                "use_fsdp_inference": True,
            },
            {
                "num_gpus": 2,
                "dp_size": 2,
                "enable_cfg_parallel": False,
                "hsdp_shard_dim": 2,
                "use_fsdp_inference": True,
            },
            {
                "num_gpus": 4,
                "tp_size": 2,
                "sp_degree": 2,
                "enable_cfg_parallel": False,
                "hsdp_shard_dim": 4,
                "use_fsdp_inference": True,
            },
        ):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    self._from_dict_with_pipeline_config(
                        WanT2V480PConfig(), kwargs={"model_path": "/fake", **invalid}
                    )

    def test_cache_dit_allows_explicit_dit_layerwise_offload(self):
        with patch.dict(os.environ, {"SGLANG_CACHE_DIT_ENABLED": "true"}):
            args = self._qwen_image_args(
                kwargs={
                    "model_path": "/data/my-model",
                    "performance_mode": "manual",
                    "dit_layerwise_offload": True,
                }
            )

        self.assertTrue(args.is_dit_layerwise_offload_selected)
        self.assertEqual(args.layerwise_offload_components, ["dit"])

    def test_bcg_rejects_explicit_layerwise_offload(self):
        """Offload hooks rebind weight storage between forwards; a captured
        graph replays the addresses recorded at capture, so the combination
        must fail at startup rather than corrupt a replay."""
        for selection in (
            {"layerwise_offload_components": ["dit"]},
            {"component_residency": {"transformer": "layerwise-offload"}},
            {"dit_cpu_offload": True},
        ):
            with self.subTest(selection=selection):
                with self.assertRaisesRegex(ValueError, "breakable-cuda-graph"):
                    self._qwen_image_args(
                        kwargs={
                            "model_path": "Qwen/Qwen-Image",
                            "enable_breakable_cuda_graph": True,
                            **selection,
                        }
                    )

    def test_bcg_ignores_non_dit_layerwise_components(self):
        """Only the DiT enters the captured graph; an encoder or VAE on
        layerwise offload must not trip the guard."""
        args = self._qwen_image_args(
            kwargs={
                "model_path": "Qwen/Qwen-Image",
                "enable_breakable_cuda_graph": True,
                "performance_mode": "manual",
                "component_residency": {"text_encoder": "layerwise-offload"},
            }
        )

        self.assertTrue(args.enable_breakable_cuda_graph)

    def test_bcg_auto_disables_when_dit_layerwise_is_auto_selected(self):
        """Auto-selected DiT placement must not turn a working flag into an
        error: the graph is the optional feature, so it is the one that
        yields."""
        args = self._from_dict_with_pipeline_config(
            MiniMaxH3PipelineConfig(),
            kwargs={
                "model_path": "MiniMaxAI/MiniMax-H3",
                "enable_breakable_cuda_graph": True,
                "performance_mode": "memory",
            },
        )

        self.assertTrue(args.is_dit_layerwise_offload_selected)
        self.assertFalse(args.enable_breakable_cuda_graph)

    def test_auto_multi_gpu_sana_wm_realtime_disables_cfg_parallel(self):
        args = self._from_dict_with_pipeline_config(
            SanaWMRealtimeConfig(),
            kwargs={
                "model_path": "Efficient-Large-Model/SANA-WM_streaming",
                "num_gpus": 2,
                "performance_mode": "auto",
            },
        )

        self.assertFalse(args.use_fsdp_inference)
        self.assertFalse(args.enable_cfg_parallel)

    def test_auto_ltx23_large_gpu_counts_prefer_sp_over_cfg_parallel(self):
        for num_gpus in (4, 8):
            with self.subTest(num_gpus=num_gpus):
                args = self._from_dict_with_pipeline_config(
                    LTX2PipelineConfig(),
                    kwargs={
                        "model_path": "Lightricks/LTX-2.3",
                        "num_gpus": num_gpus,
                        "performance_mode": "auto",
                    },
                )

                self.assertFalse(args.enable_cfg_parallel)
                self.assertEqual(args.cfg_parallel_degree, 1)
                self.assertEqual(args.sp_degree, num_gpus)
                self.assertEqual(args.ulysses_degree, num_gpus)
                self.assertEqual(args.ring_degree, 1)

    def test_manual_mode_preserves_unset_performance_args(self):
        args = self._qwen_image_args(
            kwargs={
                "model_path": "Qwen/Qwen-Image",
                "num_gpus": 2,
                "performance_mode": "manual",
            }
        )

        self._assert_offload(
            args,
            performance_mode="manual",
            use_fsdp_inference=None,
            dit_cpu_offload=None,
            dit_layerwise_offload=None,
            layerwise=None,
            text_encoder_cpu_offload=None,
            image_encoder_cpu_offload=None,
            enable_cfg_parallel=False,
        )

    def test_default_auto_keeps_image_vae_resident_when_memory_allows(self):
        args = self._qwen_image_args(kwargs={"model_path": "Qwen/Qwen-Image"})

        # 80gb > image threshold (45gb): vae and dit stay resident, while the
        # large encoders use layerwise offload.
        self._assert_offload(
            args,
            performance_mode="auto",
            use_fsdp_inference=False,
            dit_cpu_offload=False,
            vae_cpu_offload=False,
            layerwise=["text_encoder", "image_encoder"],
        )

    def test_auto_image_offloads_aux_below_resident_threshold(self):
        # 40gb < image threshold (45gb): aux incl. vae still offloaded to save vram
        args = self._qwen_image_args(
            memory_gb=40, kwargs={"model_path": "Qwen/Qwen-Image"}
        )

        self.assertEqual(args.performance_mode, "auto")
        self.assertTrue(args.dit_cpu_offload)
        self.assertEqual(
            args.layerwise_offload_components,
            ["text_encoder", "image_encoder", "vae"],
        )

    def test_auto_zimage_keeps_dit_resident_on_5090(self):
        args = self._from_dict_with_pipeline_config(
            ZImagePipelineConfig(),
            memory_gb=32,
            available_memory_gb=31,
            kwargs={
                "model_path": "Tongyi-MAI/Z-Image-Turbo",
                "performance_mode": "auto",
            },
        )

        self.assertFalse(args.dit_cpu_offload)
        self.assertEqual(
            args.layerwise_offload_components,
            ["text_encoder", "image_encoder"],
        )

    def _zimage_turbo(
        self, *, memory_gb=141, available_memory_gb=139, checkpoint_sizes=None, **kwargs
    ):
        return self._from_dict_with_pipeline_config(
            ZImagePipelineConfig(),
            memory_gb=memory_gb,
            available_memory_gb=available_memory_gb,
            checkpoint_sizes=checkpoint_sizes,
            kwargs={
                "model_path": "Tongyi-MAI/Z-Image-Turbo",
                "performance_mode": "auto",
                **kwargs,
            },
        )

    # (parameters, stored bytes) of Tongyi-MAI/Z-Image-Turbo: the DiT is stored in
    # fp32 (22.9 GiB) and served in bf16, 19.3 GiB per GPU in all
    ZIMAGE_TURBO_SIZES = {
        "transformer": (6_154_908_736, 24_619_634_944),
        "text_encoder": (4_022_468_096, 8_044_936_192),
        "vae": (83_819_683, 335_278_732),
    }

    def _residency(self, args):
        return {
            name: args.residency_mode(name)
            for name in ("transformer", "text_encoder", "image_encoder", "vae")
        }

    def test_auto_keeps_every_component_resident_when_weights_fit_twice(self):
        args = self._zimage_turbo(checkpoint_sizes=self.ZIMAGE_TURBO_SIZES)

        self.assertIsNone(args.layerwise_offload_components)
        self.assertFalse(args.dit_cpu_offload)
        self.assertFalse(args.text_encoder_cpu_offload)
        self.assertEqual(set(self._residency(args).values()), {RESIDENT})

    def test_auto_tier_preserves_explicit_encoder_placement(self):
        for kwargs, expected in (
            ({"text_encoder_cpu_offload": True}, COMPONENT_OFFLOAD),
            (
                {"component_residency": ["text_encoder=layerwise-offload"]},
                LAYERWISE_OFFLOAD,
            ),
        ):
            with self.subTest(kwargs=kwargs):
                args = self._zimage_turbo(
                    checkpoint_sizes=self.ZIMAGE_TURBO_SIZES, **kwargs
                )
                self.assertEqual(args.residency_mode("text_encoder"), expected)
                self.assertEqual(args.residency_mode("vae"), RESIDENT)

    def test_auto_tier_sizes_the_partition_the_pipeline_loads(self):
        """MiniMax-H3 loads FL2VA unless a variant or subfolder picks another
        partition, and reads its video VAE from source/: the sizer must see both,
        or it sizes the repository root, over the Hub, on every start."""

        def sizer_call(pipeline_config, **kwargs):
            sizer = Mock(return_value=None)
            # Sizing does not depend on which attention kernels this host has.
            with patch(
                "sglang.multimodal_gen.runtime.layers.attention.selector.get_attn_backend"
            ):
                self._from_dict_with_pipeline_config(
                    pipeline_config,
                    memory_gb=288,
                    available_memory_gb=280,
                    checkpoint_sizes=sizer,
                    kwargs={"performance_mode": "auto", **kwargs},
                )
            return sizer.call_args.kwargs

        h3 = "MiniMaxAI/MiniMax-H3"
        default = sizer_call(MiniMaxH3PipelineConfig(), model_path=h3)
        self.assertEqual(default["subfolder"], "FL2VA")
        select = default["select_vae_weight_files"]
        self.assertEqual(
            select("video_vae", []), ["video_vae/source/model.safetensors"]
        )
        self.assertEqual(
            select("audio_vae", ["audio_vae/a.safetensors"]),
            ["audio_vae/a.safetensors"],
        )
        cases = [
            (MiniMaxH3PipelineConfig(), {"model_variant": "ref2va"}, "Ref2VA"),
            (MiniMaxH3PipelineConfig(), {"model_subfolder": "Ref2VA"}, "Ref2VA"),
        ]
        if current_platform.is_cuda_static():
            # A derivative pipeline keeps its own default, not H3's FL2VA. The
            # VDN config pins hybrid_window_attn_h3, whose backend class only
            # exists on CUDA, and validation resolves it against the real
            # platform rather than this test's patched one. The class mocks
            # is_cuda(), so only the static enum tells the two apart here.
            cases.append(
                (VDNH3PipelineConfig(), {"model_path": "openvdn/VDN-MiniMax-H3"}, None)
            )
        for pipeline_config, kwargs, subfolder in cases:
            with self.subTest(config=type(pipeline_config).__name__, **kwargs):
                call = sizer_call(pipeline_config, **{"model_path": h3, **kwargs})
                self.assertEqual(call["subfolder"], subfolder)

    def test_auto_tier_sizes_weights_in_their_serving_precision(self):
        # fits twice in 45 GiB at bf16; the fp32-stored bytes would not
        args = self._zimage_turbo(
            memory_gb=48,
            available_memory_gb=45,
            checkpoint_sizes=self.ZIMAGE_TURBO_SIZES,
        )
        self.assertEqual(set(self._residency(args).values()), {RESIDENT})

    def test_auto_tier_sizes_diffusers_fallback_in_its_load_dtype(self):
        # diffusers loads the whole fallback pipeline in one dtype, so a checkpoint
        # with a second text encoder needs no per-encoder precision
        args = self._from_dict_with_pipeline_config(
            DiffusersGenericPipelineConfig(),
            memory_gb=141,
            available_memory_gb=139,
            checkpoint_sizes={
                "transformer": (8_331_115_584, 16_662_231_168),
                "text_encoder": (7_070_619_136, 14_141_238_272),
                "text_encoder_2": (219_315_968, 877_263_872),
                "vae": (1_215_016_515, 2_430_033_030),
            },
            kwargs={
                "model_path": "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v",
                "performance_mode": "auto",
            },
        )
        self.assertFalse(args.text_encoder_cpu_offload)
        self.assertEqual(set(self._residency(args).values()), {RESIDENT})

    def test_auto_tier_leaves_consumer_gpus_on_their_policy(self):
        for memory_gb, available_gb in ((32, 31), (24, 23)):
            with self.subTest(memory_gb=memory_gb):
                sized = self._zimage_turbo(
                    memory_gb=memory_gb,
                    available_memory_gb=available_gb,
                    checkpoint_sizes=self.ZIMAGE_TURBO_SIZES,
                )
                unsized = self._zimage_turbo(
                    memory_gb=memory_gb, available_memory_gb=available_gb
                )
                # Sized tiny VAEs (<=15% of free VRAM) stay resident on consumer
                # GPUs while DiT and encoder placement keeps the per-model policy.
                self.assertEqual(sized.residency_mode("vae"), RESIDENT)
                for name in ("transformer", "text_encoder", "image_encoder"):
                    self.assertEqual(
                        sized.residency_mode(name), unsized.residency_mode(name)
                    )
                self.assertNotEqual(sized.residency_mode("text_encoder"), RESIDENT)

    def test_auto_tier_skips_batching_and_unsized_and_sizes_shared_memory(self):
        unsized = self._zimage_turbo()
        self.assertEqual(unsized.residency_mode("text_encoder"), LAYERWISE_OFFLOAD)
        batching = self._zimage_turbo(
            checkpoint_sizes=self.ZIMAGE_TURBO_SIZES, batching_max_size=2
        )
        self.assertEqual(batching.residency_mode("text_encoder"), LAYERWISE_OFFLOAD)
        with (
            patch.dict(os.environ, {}, clear=False),
            patch.object(
                current_platform, "device_shares_host_memory", return_value=True
            ),
        ):
            # 19.3 GiB Z-Image-Turbo needs 31.3 GiB on a shared pool (12 GiB floor).
            with patch(
                "sglang.multimodal_gen.runtime.server_args.auto_tune.physical_host_memory_available_bytes",
                return_value=64 * 1024**3,
            ):
                shared_fits = self._zimage_turbo(
                    memory_gb=128,
                    available_memory_gb=64,
                    checkpoint_sizes=self.ZIMAGE_TURBO_SIZES,
                )
            with patch(
                "sglang.multimodal_gen.runtime.server_args.auto_tune.physical_host_memory_available_bytes",
                return_value=28 * 1024**3,
            ):
                shared_tight = self._zimage_turbo(
                    memory_gb=32,
                    available_memory_gb=28,
                    checkpoint_sizes=self.ZIMAGE_TURBO_SIZES,
                )
        self.assertEqual(shared_fits.residency_mode("text_encoder"), RESIDENT)
        self.assertEqual(shared_tight.residency_mode("text_encoder"), LAYERWISE_OFFLOAD)

    _P2P_TOPOLOGY_TARGET = (
        "sglang.multimodal_gen.runtime.models.encoders.folding."
        "group_has_measured_topology"
    )

    @staticmethod
    def _gib_sizes(specs: dict[str, tuple[float, int]]) -> dict[str, tuple[int, int]]:
        gib = 1024**3
        return {
            name: (int(gb * gib) // elem_bytes, int(gb * gib))
            for name, (gb, elem_bytes) in specs.items()
        }

    def test_auto_encoder_folding_uses_per_encoder_eligibility(self):
        """2560-wide Qwen3 stays replicated in auto on 2 P2P GPUs, while a cached
        4096-wide UMT5 folds and a 1280-wide CLIP vision encoder stays replicated."""
        with patch(self._P2P_TOPOLOGY_TARGET, return_value=True):
            # 11.5 GiB DiT + 7.5 GiB Qwen3 + 0.3 GiB VAE = ~19.3 GiB -> 2x is ~38.6 GiB.
            # Without folding, 35 GiB free must keep text_encoder offloaded.
            auto_args = self._zimage_turbo(
                memory_gb=40,
                available_memory_gb=35,
                checkpoint_sizes=self.ZIMAGE_TURBO_SIZES,
                num_gpus=2,
            )
            self.assertEqual(
                auto_args.residency_mode("text_encoder"), LAYERWISE_OFFLOAD
            )

            # Explicit --encoder-parallel fold divides 32-head/9728-ffn Qwen3 by 2
            # (~15.5 GiB per rank -> 2x ~31.0 GiB <= 35 GiB).
            fold_args = self._zimage_turbo(
                memory_gb=40,
                available_memory_gb=35,
                checkpoint_sizes=self.ZIMAGE_TURBO_SIZES,
                num_gpus=2,
                encoder_parallel="fold",
            )
            self.assertEqual(fold_args.residency_mode("text_encoder"), RESIDENT)

            # Mixed-width Wan2.1-I2V checkpoint: 4096-wide UMT5 folds, 1280-wide
            # CLIP stays replicated (~38.6 GiB total -> fits 2x at 78 GiB, not 76 GiB).
            with tempfile.TemporaryDirectory() as ckpt_dir:
                for comp, cfg in (
                    ("text_encoder", {"d_model": 4096, "num_heads": 64, "d_ff": 10240}),
                    (
                        "image_encoder",
                        {
                            "hidden_size": 1280,
                            "num_attention_heads": 16,
                            "intermediate_size": 5120,
                        },
                    ),
                ):
                    comp_dir = os.path.join(ckpt_dir, comp)
                    os.makedirs(comp_dir)
                    with open(os.path.join(comp_dir, "config.json"), "w") as f:
                        json.dump(cfg, f)
                wan_i2v_sizes = {
                    "transformer": (16_396_000_000, 32_792_000_000),
                    "text_encoder": (5_680_910_336, 11_361_820_672),
                    "image_encoder": (632_000_000, 2_528_000_000),
                    "vae": (126_892_531, 507_591_612),
                }
                tight = self._from_dict_with_pipeline_config(
                    WanI2V720PConfig(),
                    memory_gb=80,
                    available_memory_gb=76.0,
                    checkpoint_sizes=wan_i2v_sizes,
                    kwargs={
                        "model_path": ckpt_dir,
                        "performance_mode": "auto",
                        "num_gpus": 2,
                        "ulysses_degree": 2,
                    },
                )
                self.assertEqual(
                    tight.residency_mode("text_encoder"), LAYERWISE_OFFLOAD
                )
                fits = self._from_dict_with_pipeline_config(
                    WanI2V720PConfig(),
                    memory_gb=80,
                    available_memory_gb=78.5,
                    checkpoint_sizes=wan_i2v_sizes,
                    kwargs={
                        "model_path": ckpt_dir,
                        "performance_mode": "auto",
                        "num_gpus": 2,
                        "ulysses_degree": 2,
                    },
                )
                self.assertEqual(fits.residency_mode("text_encoder"), RESIDENT)
                self.assertEqual(fits.residency_mode("image_encoder"), RESIDENT)

    def test_auto_tier_replaces_whole_component_offload_off_cuda(self):
        # off CUDA auto has no layerwise defaults and offloads the encoder whole
        unsized = self._from_dict_with_pipeline_config(
            ZImagePipelineConfig(),
            memory_gb=192,
            available_memory_gb=190,
            is_cuda=False,
            kwargs={"model_path": "Tongyi-MAI/Z-Image-Turbo"},
        )
        sized = self._from_dict_with_pipeline_config(
            ZImagePipelineConfig(),
            memory_gb=192,
            available_memory_gb=190,
            checkpoint_sizes=self.ZIMAGE_TURBO_SIZES,
            is_cuda=False,
            kwargs={"model_path": "Tongyi-MAI/Z-Image-Turbo"},
        )

        self.assertTrue(unsized.text_encoder_cpu_offload)
        self.assertFalse(sized.text_encoder_cpu_offload)
        self.assertEqual(set(self._residency(sized).values()), {RESIDENT})

    # (parameters, stored bytes) of Lightricks/LTX-2.5-Diffusers, all bf16: 75.5 GiB
    # declared in model_index.json, 65.2 GiB without the prompt enhancer and the
    # diffusion decoder
    LTX25_SIZES = {
        "transformer": (18_987_859_200, 37_975_718_400),
        "text_encoder": (11_959_730_224, 23_919_460_448),
        "prompt_enhancer": (5_104_298_467, 10_208_596_934),
        "connectors": (3_172_227_584, 6_344_455_168),
        "vae": (726_106_225, 1_452_212_450),
        "diffusion_decoder": (417_134_000, 834_268_000),
        "vocoder": (129_085_032, 258_170_064),
        "audio_vae": (53_248_402, 106_496_804),
        "duration_head": (1_903_361, 3_806_722),
    }

    def _ltx25(self, *, available_memory_gb=139, **kwargs):
        return self._from_dict_with_pipeline_config(
            LTX25PipelineConfig(),
            memory_gb=141,
            available_memory_gb=available_memory_gb,
            checkpoint_sizes=self.LTX25_SIZES,
            kwargs={
                "model_path": "Lightricks/LTX-2.5-Diffusers",
                "performance_mode": "auto",
                **kwargs,
            },
        )

    def test_auto_tier_leaves_out_components_the_pipeline_does_not_load(self):
        # an H200: the loaded weights fit twice, every declared component does not
        args = self._ltx25()
        self.assertEqual(set(self._residency(args).values()), {RESIDENT})

        with patch.object(
            LTX25PipelineConfig, "unloaded_checkpoint_components", return_value=()
        ):
            counted = self._ltx25()
        self.assertEqual(counted.residency_mode("text_encoder"), LAYERWISE_OFFLOAD)

    def test_auto_tier_keeps_the_full_ltx25_size_with_the_diffusion_decoder(self):
        # the decoder's untiled decode needs the headroom the full size leaves
        args = self._ltx25(load_diffusion_decoder=True)
        self.assertEqual(args.residency_mode("text_encoder"), LAYERWISE_OFFLOAD)

    def test_offline_generate_plans_memory_with_the_requested_diffusion_decoder(self):
        # `sglang generate` loads the decoder as well when the CLI flag or the
        # config file asks for it
        def from_cli_args(args, unknown_args=None, default_args=None, **kwargs):
            return self._ltx25(**(kwargs.get("forced_args") or {}))

        def planned_text_encoder_mode(config=None, **flags):
            cli_args = SimpleNamespace(
                config=config,
                diffusers_kwargs=None,
                output_file_path=None,
                perf_dump_path=None,
                **flags,
            )
            sampling_params_cls = Mock()
            sampling_params_cls.supported_override_fields.return_value = {
                "use_diffusion_decoder"
            }
            sampling_params_cls.get_cli_args.return_value = {
                "prompt": "a cat",
                **flags,
            }
            deferred = []
            with (
                patch.object(ServerArgs, "from_cli_args", side_effect=from_cli_args),
                patch.object(
                    cli_generate,
                    "_resolve_cli_sampling_params_cls",
                    return_value=sampling_params_cls,
                ),
                patch.object(cli_generate.DiffGenerator, "from_pretrained") as load,
            ):
                load.side_effect = lambda **_: (
                    deferred.append(is_pipeline_import_deferred()) or DEFAULT
                )
                cli_generate.generate_cmd(cli_args)
            # only the workers may import the pipeline
            self.assertEqual(deferred, [True])
            server_args = load.call_args.kwargs["server_args"]
            self.assertTrue(server_args.load_diffusion_decoder)
            return server_args.residency_mode("text_encoder")

        self.assertEqual(
            planned_text_encoder_mode(use_diffusion_decoder=True), LAYERWISE_OFFLOAD
        )
        for extra in ("", "load_diffusion_decoder: false\n"):
            with tempfile.NamedTemporaryFile("w", suffix=".yaml") as config:
                config.write("use_diffusion_decoder: true\n" + extra)
                config.flush()
                self.assertEqual(
                    planned_text_encoder_mode(config=config.name), LAYERWISE_OFFLOAD
                )

    def test_auto_lingbot_keeps_dit_resident_on_h100(self):
        args = self._from_dict_with_pipeline_config(
            LingBotWorldCausalDMDConfig(),
            memory_gb=80,
            available_memory_gb=72,
            kwargs={
                "model_path": "robbyant/lingbot-world-fast-diffusers",
                "performance_mode": "auto",
                "text_encoder_cpu_offload": True,
            },
        )

        self.assertFalse(args.dit_cpu_offload)
        self.assertTrue(args.text_encoder_cpu_offload)
        self.assertEqual(
            args.layerwise_offload_components,
            ["image_encoder", "vae"],
        )

    def test_auto_image_preserves_explicit_dit_cpu_offload(self):
        args = self._qwen_image_args(
            kwargs={"model_path": "Qwen/Qwen-Image", "dit_cpu_offload": True}
        )

        self.assertTrue(args.dit_cpu_offload)

    def test_auto_ltx_original_replaces_component_cpu_offload(
        self,
    ):
        with patch(
            "sglang.multimodal_gen.runtime.platforms.current_platform.get_device_name",
            return_value="NVIDIA H100 80GB HBM3",
        ):
            args = self._from_dict_with_pipeline_config(
                LTX2PipelineConfig(),
                available_memory_gb=76,
                kwargs={
                    "model_path": "Lightricks/LTX-2.3",
                    "pipeline_class_name": "LTX2TwoStageHQPipeline",
                    "performance_mode": "auto",
                },
            )

        self._assert_offload(
            args,
            ltx2_two_stage_device_mode="original",
            dit_cpu_offload=False,
            text_encoder_cpu_offload=False,
            image_encoder_cpu_offload=False,
            layerwise=["text_encoder", "image_encoder", "vae"],
        )

    def test_auto_wan_keeps_single_dit_resident_on_h100(self):
        args = self._from_dict_with_pipeline_config(
            WanT2V480PConfig(),
            kwargs={"performance_mode": "auto"},
        )

        self._assert_offload(
            args,
            use_fsdp_inference=False,
            dit_cpu_offload=False,
            text_encoder_cpu_offload=False,
            image_encoder_cpu_offload=False,
            layerwise=["text_encoder", "image_encoder", "vae"],
        )

    def test_auto_wan_offloads_single_dit_below_resident_threshold(self):
        args = self._from_dict_with_pipeline_config(
            WanT2V480PConfig(),
            memory_gb=48,
            kwargs={"performance_mode": "auto"},
        )

        self.assertTrue(args.dit_cpu_offload)
        self.assertEqual(
            args.layerwise_offload_components,
            ["text_encoder", "image_encoder", "vae"],
        )

    def test_auto_wan2_2_a14b_layerwise_offload_adds_dit(self):
        for pipeline_config, model_path in (
            (Wan2_2_T2V_A14B_Config(), "Wan-AI/Wan2.2-T2V-A14B-Diffusers"),
            (Wan2_2_I2V_A14B_Config(), "Wan-AI/Wan2.2-I2V-A14B-Diffusers"),
        ):
            with self.subTest(pipeline_config=pipeline_config.__class__.__name__):
                args = self._from_dict_with_pipeline_config(
                    pipeline_config,
                    kwargs={
                        "model_path": model_path,
                        "performance_mode": "auto",
                    },
                )

                self._assert_offload(
                    args,
                    use_fsdp_inference=False,
                    dit_cpu_offload=True,
                    text_encoder_cpu_offload=False,
                    image_encoder_cpu_offload=False,
                    dit_offload_prefetch_size=2,
                    layerwise=["dit", "text_encoder", "image_encoder", "vae"],
                    residency={"transformer": LAYERWISE_OFFLOAD},
                )

    # bf16 bytes as the loader holds them; the checkpoint stores fp32
    WAN22_T2V_A14B_SIZES = {
        "transformer": (14_288_901_184, 57_155_604_736),
        "transformer_2": (14_288_901_184, 57_155_604_736),
        "text_encoder": (5_680_910_336, 11_361_820_672),
        "vae": (126_892_531, 507_591_612),
    }

    H3_FL2VA_SIZES = {
        "transformer": (33_122_992_912, 66_245_985_824),
        "text_encoder": (33_357_390_064, 66_714_780_128),
        "audio_vae": (151_326_585, 605_306_340),
    }

    # what torch reports the cards can allocate, and what a fresh process sees free
    RTX_5090_GB = (31.36, 30.86)
    RTX_PRO_6000_GB = (94.97, 94.4)

    def _h3_args(self, *, num_gpus, available_memory_gb, memory_gb=None, **kwargs):
        return self._from_dict_with_pipeline_config(
            MiniMaxH3PipelineConfig(),
            memory_gb=memory_gb or int(available_memory_gb) + 1,
            available_memory_gb=available_memory_gb,
            checkpoint_sizes=self.H3_FL2VA_SIZES,
            kwargs={
                "model_path": "MiniMaxAI/MiniMax-H3",
                "model_variant": "fl2va",
                "performance_mode": "auto",
                "num_gpus": num_gpus,
                **kwargs,
            },
        )

    def _wan_args(
        self,
        *,
        mode,
        available_memory_gb,
        memory_gb=None,
        sizes=WAN22_T2V_A14B_SIZES,
        **kwargs,
    ):
        return self._from_dict_with_pipeline_config(
            Wan2_2_T2V_A14B_Config(),
            memory_gb=memory_gb or int(available_memory_gb) + 1,
            available_memory_gb=available_memory_gb,
            checkpoint_sizes=sizes,
            kwargs={
                "model_path": "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
                "performance_mode": mode,
                **kwargs,
            },
        )

    @staticmethod
    def _placement(args):
        return {
            "use_fsdp_inference": args.use_fsdp_inference,
            "dit_cpu_offload": args.dit_cpu_offload,
            "dit_layerwise_offload": args.dit_layerwise_offload,
            "text_encoder_cpu_offload": args.text_encoder_cpu_offload,
            "vae_cpu_offload": args.vae_cpu_offload,
            "layerwise_offload_components": args.layerwise_offload_components,
            "dit_offload_prefetch_size": args.dit_offload_prefetch_size,
            **{
                name: args.residency_mode(name)
                for name in ("transformer", "text_encoder", "vae")
            },
        }

    def test_auto_keeps_its_placement_with_the_checkpoint_sized(self):
        # below keep_resident_min_available_gb auto streams the DiTs as before
        wan = self._wan_args(mode="auto", available_memory_gb=94.4)
        h3 = self._h3_args(num_gpus=1, available_memory_gb=94.4)

        self.assertEqual(wan.residency_mode("transformer"), LAYERWISE_OFFLOAD)
        self.assertEqual(wan.residency_mode("transformer_2"), LAYERWISE_OFFLOAD)
        self.assertEqual(h3.residency_mode("transformer"), LAYERWISE_OFFLOAD)

    def test_speed_dual_expert_80gb_uses_snapshot_offload(self):
        # 80 GiB H100 (79.1 GiB capacity): 2x14B Wan2.2 weights (~59-64 GiB)
        # leave under 24 GiB of runtime headroom for 720p denoise + FP32 VAE.
        # Default speed mode swaps the two mutually exclusive experts via
        # zero-D2H snapshot-offload while keeping the text encoder resident.
        args = self._wan_args(
            mode="speed",
            available_memory_gb=78.5,
            memory_gb=79.1,
            num_gpus=2,
            enable_cfg_parallel=True,
        )
        self.assertEqual(args.residency_mode("transformer"), SNAPSHOT_OFFLOAD)
        self.assertEqual(args.residency_mode("transformer_2"), SNAPSHOT_OFFLOAD)
        self.assertEqual(args.residency_mode("text_encoder"), RESIDENT)
        self.assertEqual(args.residency_mode("vae"), RESIDENT)
        self.assertIsNone(args.layerwise_offload_components)

    def test_speed_dual_expert_80gb_with_explicit_resident_dit_offloads_idle_text_encoder(
        self,
    ):
        # When the caller explicitly pins DiTs resident (--dit-cpu-offload false)
        # on an 80 GiB card, honor that placement and snapshot-offload the unset
        # idle text_encoder to reclaim 5-11 GiB for denoise + VAE activations.
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
            args = self._wan_args(
                mode="speed",
                available_memory_gb=78.5,
                memory_gb=79.1,
                num_gpus=2,
                enable_cfg_parallel=True,
                dit_cpu_offload=False,
            )
            self.assertEqual(args.residency_mode("transformer"), RESIDENT)
            self.assertEqual(args.residency_mode("transformer_2"), RESIDENT)
            self.assertEqual(args.residency_mode("text_encoder"), SNAPSHOT_OFFLOAD)
            self.assertEqual(args.residency_mode("vae"), RESIDENT)
            if sys.platform == "linux":
                self.assertEqual(
                    os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
                    "expandable_segments:True",
                )

            # Explicit text_encoder placement still wins over the default.
            pinned = self._wan_args(
                mode="speed",
                available_memory_gb=78.5,
                memory_gb=79.1,
                num_gpus=2,
                enable_cfg_parallel=True,
                dit_cpu_offload=False,
                text_encoder_cpu_offload=False,
            )
            self.assertEqual(pinned.residency_mode("text_encoder"), RESIDENT)

    def test_speed_keeps_the_resident_placement_wherever_the_weights_fit(self):
        # 63.3 GiB of Wan weights on 94.4 GiB; unsized weights keep it too
        args = self._wan_args(mode="speed", available_memory_gb=94.4)
        unsized = self._wan_args(mode="speed", available_memory_gb=94.4, sizes=None)

        self.assertEqual(self._placement(args), self._placement(unsized))
        self.assertFalse(args.dit_cpu_offload)
        self.assertFalse(args.dit_layerwise_offload)
        self.assertIsNone(args.layerwise_offload_components)

    def test_speed_sizes_the_encoders_by_their_tp_shard(self):
        # TP2 on 79 GiB: 30.9 DiT + 31.1 TE + 0.6 audio VAE per rank fit, so the
        # placement stays resident; a whole 62 GiB encoder per rank would not
        args = self._h3_args(
            num_gpus=2, available_memory_gb=79, tp_size=2, performance_mode="speed"
        )

        self.assertFalse(args.dit_cpu_offload)
        self.assertFalse(args.text_encoder_cpu_offload)
        self.assertIsNone(args.layerwise_offload_components)

    def test_speed_folds_the_encoders_only_where_the_loader_does(self):
        # Ulysses4 on 94.4 GiB: 61.7 DiT + 15.5 TE folded over peer-to-peer fit;
        # without it each rank would hold the whole 62 GiB TE, so speed places
        # like auto
        target = (
            "sglang.multimodal_gen.runtime.models.encoders.folding."
            "group_has_measured_topology"
        )
        for p2p, mode in ((True, RESIDENT), (False, LAYERWISE_OFFLOAD)):
            with self.subTest(p2p=p2p), patch(target, return_value=p2p):
                speed, auto = (
                    self._h3_args(
                        num_gpus=4,
                        available_memory_gb=94.4,
                        ulysses_degree=4,
                        performance_mode=performance_mode,
                    )
                    for performance_mode in ("speed", "auto")
                )
                self.assertEqual(speed.residency_mode("transformer"), mode)
                self.assertEqual(speed.residency_mode("text_encoder"), mode)
                if not p2p:
                    self.assertEqual(self._placement(speed), self._placement(auto))

    def test_speed_places_like_auto_when_the_weights_do_not_fit(self):
        # 124 GiB of H3 weights exceed a 96 GB card; both Wan experts and the
        # H3 DiT exceed a 5090
        pro_6000, rtx_5090 = self.RTX_PRO_6000_GB, self.RTX_5090_GB
        cases = (
            lambda mode: self._h3_args(
                num_gpus=1,
                available_memory_gb=pro_6000[1],
                memory_gb=pro_6000[0],
                performance_mode=mode,
            ),
            lambda mode: self._wan_args(
                mode=mode, available_memory_gb=rtx_5090[1], memory_gb=rtx_5090[0]
            ),
            lambda mode: self._h3_args(
                num_gpus=1,
                available_memory_gb=rtx_5090[1],
                memory_gb=rtx_5090[0],
                performance_mode=mode,
            ),
        )
        for index, make in enumerate(cases):
            with self.subTest(case=index):
                speed, auto = make("speed"), make("auto")
                self.assertEqual(self._placement(speed), self._placement(auto))
                self.assertIn("dit", speed.layerwise_offload_components)

    def test_speed_places_by_what_the_cards_can_allocate(self):
        # Ulysses2 over peer-to-peer: 61.7 DiT + 31.1 TE + 0.6 audio VAE per rank
        # fit a 96 GB card whatever another process holds; free memory is never
        # read (reading it would leave a CUDA context on every GPU)
        target = (
            "sglang.multimodal_gen.runtime.models.encoders.folding."
            "group_has_measured_topology"
        )
        with patch(target, return_value=True):
            args = self._h3_args(
                num_gpus=2,
                available_memory_gb={},
                memory_gb=self.RTX_PRO_6000_GB[0],
                ulysses_degree=2,
                performance_mode="speed",
            )

        self.assertEqual(args.residency_mode("transformer"), RESIDENT)
        self.assertEqual(args.residency_mode("text_encoder"), RESIDENT)
        self.assertIsNone(args.layerwise_offload_components)

    def test_speed_counts_only_the_weights_main_keeps_resident(self):
        # explicitly streamed DiTs on a 5090 leave 11 GiB of encoder and VAE,
        # which fit, so speed keeps them resident as main's speed does
        capacity_gb, free_gb = self.RTX_5090_GB
        args = self._wan_args(
            mode="speed",
            available_memory_gb=free_gb,
            memory_gb=capacity_gb,
            dit_layerwise_offload=True,
        )

        self.assertEqual(args.residency_mode("transformer"), LAYERWISE_OFFLOAD)
        self.assertEqual(args.residency_mode("text_encoder"), RESIDENT)
        self.assertFalse(args.text_encoder_cpu_offload)

    def test_speed_keeps_main_placement_where_the_dit_is_split_otherwise(self):
        # FSDP and pipeline parallelism split the DiT in ways the per-rank sum
        # does not follow, so speed keeps main's resident defaults
        capacity_gb, free_gb = self.RTX_5090_GB
        for split in ({"use_fsdp_inference": True}, {"pp_size": 2}):
            with self.subTest(**split):
                args = self._wan_args(
                    mode="speed",
                    available_memory_gb=free_gb,
                    memory_gb=capacity_gb,
                    num_gpus=2,
                    **split,
                )
                self.assertFalse(args.dit_cpu_offload)
                self.assertFalse(args.dit_layerwise_offload)
                self.assertFalse(args.text_encoder_cpu_offload)
                self.assertIsNone(args.layerwise_offload_components)

    def test_speed_admin_api_key_env_matches_cli_at_adaln_admission_boundary(self):
        """SGLANG_ADMIN_API_KEY must be resolved before speed sizing so it disables
        the online AdaLN discount identically to --admin-api-key."""
        large_vae_sizes = self._gib_sizes(
            {
                "transformer": (61.73, 2),
                "text_encoder": (48.0, 2),
                "video_vae": (9.8, 4),
            }
        )
        base_kwargs = {
            "model_path": "MiniMaxAI/MiniMax-H3",
            "model_variant": "fl2va",
            "performance_mode": "speed",
            "num_gpus": 4,
            "ulysses_degree": 4,
        }

        def make(extra_kwargs=None, env_key=None):
            env_patch = {"SGLANG_ADMIN_API_KEY": env_key} if env_key is not None else {}
            with (
                patch(self._P2P_TOPOLOGY_TARGET, return_value=True),
                patch.dict(os.environ, env_patch, clear=False),
            ):
                if env_key is None:
                    os.environ.pop("SGLANG_ADMIN_API_KEY", None)
                return self._from_dict_with_pipeline_config(
                    MiniMaxH3PipelineConfig(),
                    memory_gb=80.0,
                    available_memory_gb=78.5,
                    checkpoint_sizes=large_vae_sizes,
                    kwargs={**base_kwargs, **(extra_kwargs or {})},
                )

        no_key = make()
        self.assertTrue(no_key.minimax_h3_adaln_online)
        self.assertEqual(no_key.residency_mode("transformer"), RESIDENT)
        self.assertEqual(no_key.residency_mode("text_encoder"), RESIDENT)

        cli_key = make(extra_kwargs={"admin_api_key": "sk-test"})
        env_key = make(env_key="sk-test")
        for key_args in (cli_key, env_key):
            self.assertFalse(key_args.minimax_h3_adaln_online)
            self.assertEqual(key_args.residency_mode("transformer"), LAYERWISE_OFFLOAD)
        self.assertEqual(self._placement(env_key), self._placement(cli_key))

    def test_online_adaln_savings_scales_with_gpu_plans_width_and_tp_deficit(self):
        """Online AdaLN sizing follows SGLANG_DIFFUSION_MINIMAX_H3_ADALN_GPU_PLANS
        and plan width, including negative savings when the slab exceeds the TP shard."""
        # At 64 plans (width 4), net savings is ~22.0 GiB (61.73 - 22.0 + 12 + 9.8 = 61.5 GiB
        # + 7.5 GiB headroom = 69.0 GiB <= 75 GiB -> speed keeps resident).
        # At 256 plans (width 4), the slab grows to ~9.25 GiB (+6.94 GiB), pushing
        # required VRAM to ~76.0 GiB > 75 GiB -> speed falls back to auto.
        sizes = self._gib_sizes(
            {
                "transformer": (61.73, 2),
                "text_encoder": (48.0, 2),
                "video_vae": (9.8, 4),
            }
        )

        def make(plans: str, extra_kwargs=None):
            with (
                patch(self._P2P_TOPOLOGY_TARGET, return_value=True),
                patch.dict(
                    os.environ,
                    {"SGLANG_DIFFUSION_MINIMAX_H3_ADALN_GPU_PLANS": plans},
                    clear=False,
                ),
            ):
                return self._from_dict_with_pipeline_config(
                    MiniMaxH3PipelineConfig(),
                    memory_gb=75.0,
                    available_memory_gb=73.5,
                    checkpoint_sizes=sizes,
                    kwargs={
                        "model_path": "MiniMaxAI/MiniMax-H3",
                        "model_variant": "fl2va",
                        "performance_mode": "speed",
                        "num_gpus": 4,
                        "ulysses_degree": 4,
                        **(extra_kwargs or {}),
                    },
                )

        default_plans = make("64")
        self.assertEqual(default_plans.residency_mode("transformer"), RESIDENT)
        self.assertEqual(default_plans.residency_mode("text_encoder"), RESIDENT)

        large_plans = make("256")
        self.assertEqual(large_plans.residency_mode("transformer"), LAYERWISE_OFFLOAD)

        # TP=4 shard (~6.07 GiB) < 256-plan width-4 slab (~9.25 GiB) -> negative savings
        # (~-3.18 GiB) adds the slab's extra VRAM cost instead of clamping to 0.
        with patch.dict(
            os.environ,
            {"SGLANG_DIFFUSION_MINIMAX_H3_ADALN_GPU_PLANS": "256"},
            clear=False,
        ):
            tp4 = self._h3_args(
                num_gpus=4,
                available_memory_gb=78.5,
                memory_gb=80.0,
                tp_size=4,
                performance_mode="speed",
                minimax_h3_adaln_online=True,
            )
            savings_gb = tp4.pipeline_config.auto_resident_weight_savings_gb(tp4)
        self.assertLess(savings_gb, -3.0)

    def test_diffusers_backend_counts_full_unsharded_weights_with_tp(self):
        """Diffusers moves the whole pipeline onto each GPU without TP sharding,
        so --backend diffusers --num-gpus 4 --tp-size 4 keeps offload on 40 GiB."""
        wan_a14b_sizes = self._gib_sizes(
            {
                "transformer": (28.0, 2),
                "transformer_2": (28.0, 2),
                "text_encoder": (11.4, 2),
                "vae": (0.5, 4),
            }
        )
        for mode in ("auto", "speed"):
            with self.subTest(mode=mode):
                args = self._from_dict_with_pipeline_config(
                    DiffusersGenericPipelineConfig(),
                    memory_gb=40.0,
                    available_memory_gb=39.2,
                    checkpoint_sizes=wan_a14b_sizes,
                    kwargs={
                        "model_path": "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
                        "backend": "diffusers",
                        "performance_mode": mode,
                        "num_gpus": 4,
                        "tp_size": 4,
                    },
                )
                self.assertTrue(args.dit_cpu_offload)
                self.assertNotEqual(args.residency_mode("transformer"), RESIDENT)
                self.assertNotEqual(args.residency_mode("text_encoder"), RESIDENT)

    def test_speed_dual_expert_resolves_implicit_sp_and_cfg_identically(self):
        """Equivalent explicit and inferred 8xH100 CFG2+SP4 launches must choose
        the same all-resident Wan2.2 placement (9 GiB headroom, not 24 GiB)."""
        variants = (
            {"num_gpus": 8, "cfg_parallel_degree": 2, "ulysses_degree": 4},
            {"num_gpus": 8, "cfg_parallel_degree": 2},
            {"num_gpus": 8},
            {"num_gpus": 8, "cfg_parallel_degree": 2, "kv_gather_degree": 4},
        )
        placements = []
        for kwargs in variants:
            with self.subTest(**kwargs):
                args = self._wan_args(
                    mode="speed",
                    available_memory_gb=78.5,
                    memory_gb=79.1,
                    **kwargs,
                )
                self.assertEqual(args.cfg_parallel_degree, 2)
                self.assertEqual(args.sp_degree, 4)
                for comp in ("transformer", "transformer_2", "text_encoder", "vae"):
                    self.assertEqual(args.residency_mode(comp), RESIDENT)
                placements.append(self._placement(args))
        for placement in placements[1:]:
            self.assertEqual(placement, placements[0])

    def test_speed_activation_headroom_and_sharded_dual_expert_joint_snapshot(self):
        """Speed mode enforces activation headroom before admitting all-resident
        and snapshot-offloads experts + text_encoder jointly on 8x24 GiB TP4 CFG2."""
        # Z-Image-Turbo (~19.3 GiB) on 24 GiB leaves < 6 GiB image headroom -> falls back.
        zimage_24 = self._zimage_turbo(
            memory_gb=24.0,
            available_memory_gb=23.2,
            checkpoint_sizes=self.ZIMAGE_TURBO_SIZES,
            performance_mode="speed",
        )
        self.assertEqual(zimage_24.residency_mode("text_encoder"), LAYERWISE_OFFLOAD)

        # Wan2.2-5B (~21.9 GiB) on 32 GiB leaves < 11.5 GiB video headroom -> falls back.
        wan5b_sizes = self._gib_sizes(
            {"transformer": (10.0, 2), "text_encoder": (11.4, 2), "vae": (0.5, 4)}
        )
        wan5b_32 = self._from_dict_with_pipeline_config(
            Wan2_2_TI2V_5B_Config(),
            memory_gb=32.0,
            available_memory_gb=31.2,
            checkpoint_sizes=wan5b_sizes,
            kwargs={
                "model_path": "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
                "performance_mode": "speed",
            },
        )
        self.assertEqual(wan5b_32.residency_mode("text_encoder"), LAYERWISE_OFFLOAD)

        # Speed fallback with --direct-gpu-weight-loading keeps the direct-loaded
        # DiT resident while still offloading the encoder on 32 GiB.
        wan5b_32_direct = self._from_dict_with_pipeline_config(
            Wan2_2_TI2V_5B_Config(),
            memory_gb=32.0,
            available_memory_gb=31.2,
            checkpoint_sizes=wan5b_sizes,
            kwargs={
                "model_path": "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
                "performance_mode": "speed",
                "direct_gpu_weight_loading": True,
            },
        )
        self.assertFalse(wan5b_32_direct.dit_cpu_offload)
        self.assertEqual(wan5b_32_direct.residency_mode("transformer"), RESIDENT)
        self.assertEqual(
            wan5b_32_direct.residency_mode("text_encoder"), LAYERWISE_OFFLOAD
        )
        with self.assertRaisesRegex(ValueError, "GPU-resident DiT"):
            self._from_dict_with_pipeline_config(
                Wan2_2_TI2V_5B_Config(),
                memory_gb=32.0,
                available_memory_gb=31.2,
                checkpoint_sizes=wan5b_sizes,
                kwargs={
                    "model_path": "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
                    "performance_mode": "speed",
                    "direct_gpu_weight_loading": True,
                    "dit_cpu_offload": True,
                },
            )

        # Wan2.2-A14B on 8x24 GiB: TP8 keeps everything resident, while TP4+CFG2
        # snapshot-offloads both experts and idle text_encoder to fit 14 GiB headroom.
        wan_a14b_28g_sizes = self._gib_sizes(
            {
                "transformer": (28.0, 2),
                "transformer_2": (28.0, 2),
                "text_encoder": (11.4, 2),
                "vae": (0.5, 4),
            }
        )
        tp8 = self._wan_args(
            mode="speed",
            available_memory_gb=23.2,
            memory_gb=24.0,
            sizes=wan_a14b_28g_sizes,
            num_gpus=8,
            tp_size=8,
        )
        for comp in ("transformer", "transformer_2", "text_encoder", "vae"):
            self.assertEqual(tp8.residency_mode(comp), RESIDENT)

        tp4_cfg2 = self._wan_args(
            mode="speed",
            available_memory_gb=23.2,
            memory_gb=24.0,
            sizes=wan_a14b_28g_sizes,
            num_gpus=8,
            tp_size=4,
            cfg_parallel_degree=2,
        )
        self.assertEqual(tp4_cfg2.residency_mode("transformer"), SNAPSHOT_OFFLOAD)
        self.assertEqual(tp4_cfg2.residency_mode("transformer_2"), SNAPSHOT_OFFLOAD)
        self.assertEqual(tp4_cfg2.residency_mode("text_encoder"), SNAPSHOT_OFFLOAD)
        self.assertEqual(tp4_cfg2.residency_mode("vae"), RESIDENT)

    def test_auto_sharded_multi_gpu_keeps_fitting_dit_out_of_layerwise(self):
        """TP>1 auto launches keep a fitting DiT out of layerwise offload while
        still streaming when unsized."""
        with patch(self._P2P_TOPOLOGY_TARGET, return_value=True):
            for num_gpus, tp, ulysses, avail, cap in (
                (8, 8, 1, 23.2, 24.0),
                (4, 2, 2, 78.5, 80.0),
            ):
                with self.subTest(model="h3", num_gpus=num_gpus, tp=tp):
                    args = self._from_dict_with_pipeline_config(
                        MiniMaxH3PipelineConfig(),
                        memory_gb=cap,
                        available_memory_gb=avail,
                        dit_parameter_count=self.H3_FL2VA_SIZES["transformer"][0],
                        checkpoint_sizes=self.H3_FL2VA_SIZES,
                        kwargs={
                            "model_path": "MiniMaxAI/MiniMax-H3",
                            "model_variant": "fl2va",
                            "performance_mode": "auto",
                            "num_gpus": num_gpus,
                            "tp_size": tp,
                            **({"ulysses_degree": ulysses} if ulysses > 1 else {}),
                        },
                    )
                    self.assertNotEqual(
                        args.residency_mode("transformer"), LAYERWISE_OFFLOAD
                    )
                    self.assertTrue(args.minimax_h3_adaln_online)

        wan_tp4 = self._from_dict_with_pipeline_config(
            Wan2_2_T2V_A14B_Config(),
            memory_gb=32.0,
            available_memory_gb=31.2,
            dit_parameter_count=self.WAN22_T2V_A14B_SIZES["transformer"][0],
            checkpoint_sizes=self.WAN22_T2V_A14B_SIZES,
            kwargs={
                "model_path": "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
                "performance_mode": "auto",
                "num_gpus": 8,
                "tp_size": 4,
                "cfg_parallel_degree": 2,
            },
        )
        self.assertNotEqual(wan_tp4.residency_mode("transformer"), LAYERWISE_OFFLOAD)

        wan_unsized = self._wan_args(
            mode="auto",
            available_memory_gb=31.2,
            memory_gb=32.0,
            sizes=None,
            num_gpus=8,
            tp_size=4,
            cfg_parallel_degree=2,
        )
        self.assertEqual(wan_unsized.residency_mode("transformer"), LAYERWISE_OFFLOAD)

    def test_auto_vae_residency_follows_sized_vram_share(self):
        """Sized VAEs <=15% of free VRAM stay resident in auto; large fp32 VAEs
        still stream layerwise on tight cards."""
        for vae_gib, avail_gib, expected in (
            (1.5, 23.2, RESIDENT),
            (9.8, 23.2, LAYERWISE_OFFLOAD),
            (9.8, 31.2, LAYERWISE_OFFLOAD),
            (9.8, 78.5, RESIDENT),
        ):
            with self.subTest(vae_gib=vae_gib, avail_gib=avail_gib):
                sizes = {
                    **self.H3_FL2VA_SIZES,
                    **self._gib_sizes({"video_vae": (vae_gib, 4)}),
                }
                args = self._from_dict_with_pipeline_config(
                    MiniMaxH3PipelineConfig(),
                    memory_gb=avail_gib + 1.0,
                    available_memory_gb=avail_gib,
                    checkpoint_sizes=sizes,
                    kwargs={
                        "model_path": "MiniMaxAI/MiniMax-H3",
                        "model_variant": "fl2va",
                        "performance_mode": "auto",
                    },
                )
                self.assertEqual(args.residency_mode("video_vae"), expected)

    def test_vidu_s3_24g_overflow_layerwise_and_variant_realtime_scope(self):
        """Vidu-S3 editing-mini falls back to DiT layerwise below 28 GiB and is
        not classified as realtime, while avatar-mini remains realtime."""
        from sglang.multimodal_gen.runtime.entrypoints.openai.realtime.registry import (
            has_realtime_model_adapter,
        )

        vidu_sizes = self._gib_sizes(
            {
                "transformer": (15.6, 1),
                "transformer_2": (15.6, 1),
                "text_encoder": (17.2, 2),
                "vae": (0.5, 2),
            }
        )
        editing = self._from_dict_with_pipeline_config(
            ViduS3PipelineConfig(),
            memory_gb=24.0,
            available_memory_gb=23.2,
            dit_parameter_count=vidu_sizes["transformer"][0],
            checkpoint_sizes=vidu_sizes,
            kwargs={
                "model_path": "GensPI/Vidu-S3",
                "model_variant": "editing-mini",
                "performance_mode": "auto",
            },
        )
        self.assertEqual(editing.residency_mode("transformer"), LAYERWISE_OFFLOAD)
        self.assertEqual(editing.residency_mode("transformer_2"), LAYERWISE_OFFLOAD)
        self.assertEqual(editing.residency_mode("vae"), RESIDENT)
        self.assertFalse(has_realtime_model_adapter(editing))

        avatar = self._from_dict_with_pipeline_config(
            ViduS3PipelineConfig(),
            memory_gb=32.0,
            available_memory_gb=31.2,
            checkpoint_sizes=vidu_sizes,
            kwargs={
                "model_path": "GensPI/Vidu-S3",
                "model_variant": "avatar-mini",
                "performance_mode": "auto",
            },
        )
        self.assertTrue(has_realtime_model_adapter(avatar))

    def test_auto_wan2_2_a14b_keeps_both_experts_resident_above_120gb(self):
        for pipeline_config, model_path in (
            (Wan2_2_T2V_A14B_Config(), "Wan-AI/Wan2.2-T2V-A14B-Diffusers"),
            (Wan2_2_I2V_A14B_Config(), "Wan-AI/Wan2.2-I2V-A14B-Diffusers"),
        ):
            with self.subTest(pipeline_config=pipeline_config.__class__.__name__):
                args = self._from_dict_with_pipeline_config(
                    pipeline_config,
                    memory_gb=141,
                    available_memory_gb=139,
                    kwargs={"model_path": model_path, "performance_mode": "auto"},
                )

                self.assertFalse(args.dit_cpu_offload)
                self.assertEqual(args.residency_mode("transformer"), RESIDENT)
                self.assertEqual(args.residency_mode("transformer_2"), RESIDENT)
                self.assertEqual(args.residency_mode("vae"), RESIDENT)
                self.assertEqual(
                    args.layerwise_offload_components,
                    ["text_encoder", "image_encoder"],
                )

                # two 14B experts plus T5 fit twice over: the encoder joins them
                rich = self._from_dict_with_pipeline_config(
                    pipeline_config,
                    memory_gb=288,
                    available_memory_gb=280,
                    checkpoint_sizes={
                        "transformer": (14_288_901_184, 57_155_604_736),
                        "transformer_2": (14_288_901_184, 57_155_604_736),
                        "text_encoder": (5_680_910_336, 22_723_641_344),
                        "vae": (126_892_531, 507_570_124),
                    },
                    kwargs={"model_path": model_path, "performance_mode": "auto"},
                )
                self.assertIsNone(rich.layerwise_offload_components)
                self.assertEqual(rich.residency_mode("text_encoder"), RESIDENT)
                self.assertEqual(rich.residency_mode("transformer_2"), RESIDENT)

    def test_auto_wan2_1_14b_keeps_dit_resident_on_h100(self):
        for pipeline_config, model_path in (
            (WanT2V720PConfig(), "Wan-AI/Wan2.1-T2V-14B-Diffusers"),
            (WanI2V480PConfig(), "Wan-AI/Wan2.1-I2V-14B-480P-Diffusers"),
            (WanI2V720PConfig(), "Wan-AI/Wan2.1-I2V-14B-720P-Diffusers"),
        ):
            with self.subTest(pipeline_config=pipeline_config.__class__.__name__):
                args = self._from_dict_with_pipeline_config(
                    pipeline_config,
                    kwargs={
                        "model_path": model_path,
                        "performance_mode": "auto",
                    },
                )

                self.assertTrue(args.layerwise_offload_components)
                self.assertFalse(args.dit_cpu_offload)
                self.assertEqual(args.dit_offload_prefetch_size, 0.0)
                self.assertEqual(
                    args.layerwise_offload_components,
                    ["text_encoder", "image_encoder", "vae"],
                )

    def test_auto_wan2_1_14b_offloads_dit_below_resident_threshold(self):
        args = self._from_dict_with_pipeline_config(
            WanI2V720PConfig(),
            memory_gb=48,
            kwargs={
                "model_path": "Wan-AI/Wan2.1-I2V-14B-720P-Diffusers",
                "performance_mode": "auto",
            },
        )

        self.assertTrue(args.dit_cpu_offload)

    def test_auto_wan2_1_14b_streams_a_dit_that_overflows_the_card(self):
        """With no placement flags, a Wan2.1 14B DiT OOMed on 24 GB cards."""
        i2v_path = "Wan-AI/Wan2.1-I2V-14B-480P-Diffusers"
        for pipeline_config, model_path, kwargs in (
            (WanT2V720PConfig(), "Wan-AI/Wan2.1-T2V-14B-Diffusers", {}),
            (WanI2V480PConfig(), i2v_path, {}),
            (
                WanI2V480PConfig(),
                i2v_path,
                {"num_gpus": 8, "enable_cfg_parallel": True, "ulysses_degree": 4},
            ),
        ):
            with self.subTest(model_path=model_path, **kwargs):
                args = self._from_dict_with_pipeline_config(
                    pipeline_config,
                    memory_gb=24,
                    dit_parameter_count=16_000_000_000,
                    kwargs={
                        "model_path": model_path,
                        "performance_mode": "auto",
                        **kwargs,
                    },
                )

                self.assertEqual(args.residency_mode("transformer"), LAYERWISE_OFFLOAD)
                self.assertEqual(args.layerwise_offload_components[0], "dit")

    def test_auto_qwen_image_streams_a_dit_that_overflows_the_card(self):
        """Flagless, every Qwen-Image-Edit-2511 request OOMed with 24 GiB free."""
        for pipeline_config, model_path in (
            (QwenImagePipelineConfig(), "Qwen/Qwen-Image"),
            (QwenImageEditPlus_2511_PipelineConfig(), "Qwen/Qwen-Image-Edit-2511"),
            (QwenImageLayeredPipelineConfig(), "Qwen/Qwen-Image-Layered"),
        ):
            for memory_gb in (24, 32):
                with self.subTest(model_path=model_path, memory_gb=memory_gb):
                    args = self._from_dict_with_pipeline_config(
                        pipeline_config,
                        memory_gb=memory_gb,
                        dit_parameter_count=20_430_401_088,
                        kwargs={"model_path": model_path, "performance_mode": "auto"},
                    )

                    self.assertEqual(
                        args.residency_mode("transformer"), LAYERWISE_OFFLOAD
                    )

    def test_auto_qwen_image_21_streams_a_dit_that_overflows_the_card(self):
        """Whole-DiT offload OOMed with 16 GiB free; 24 GiB still holds it."""
        for memory_gb, mode in ((16, LAYERWISE_OFFLOAD), (24, COMPONENT_OFFLOAD)):
            with self.subTest(memory_gb=memory_gb):
                args = self._from_dict_with_pipeline_config(
                    QwenImage21PipelineConfig(),
                    memory_gb=memory_gb,
                    dit_parameter_count=7_140_000_000,
                    kwargs={
                        "model_path": "Qwen/Qwen-Image-2.1",
                        "performance_mode": "auto",
                    },
                )

                self.assertEqual(args.residency_mode("transformer"), mode)

    def test_auto_ltx2_streams_a_dit_that_does_not_fit_the_card(self):
        """Flagless, every LTX-2 request OOMed with 40 or 24 GiB free."""
        for memory_gb in (40, 24):
            with self.subTest(memory_gb=memory_gb):
                args = self._from_dict_with_pipeline_config(
                    LTX2PipelineConfig(),
                    memory_gb=memory_gb,
                    dit_parameter_count=19_000_000_000,
                    kwargs={
                        "model_path": "Lightricks/LTX-2",
                        "performance_mode": "auto",
                    },
                )

                self.assertEqual(args.residency_mode("transformer"), LAYERWISE_OFFLOAD)

    def test_ltx2_dit_stays_off_layerwise_when_it_fits_in_auto_mode(self):
        for memory_gb in (50, 76):
            with self.subTest(memory_gb=memory_gb):
                args = self._from_dict_with_pipeline_config(
                    LTX2PipelineConfig(),
                    memory_gb=memory_gb,
                    dit_parameter_count=19_000_000_000,
                    kwargs={
                        "model_path": "Lightricks/LTX-2",
                        "performance_mode": "auto",
                    },
                )

                self.assertNotEqual(
                    args.residency_mode("transformer"), LAYERWISE_OFFLOAD
                )

    def test_ltx2_memory_mode_streams_the_dit_whatever_the_free_memory(self):
        args = self._from_dict_with_pipeline_config(
            LTX2PipelineConfig(),
            memory_gb=130,
            dit_parameter_count=19_000_000_000,
            kwargs={"model_path": "Lightricks/LTX-2", "performance_mode": "memory"},
        )

        self.assertEqual(args.residency_mode("transformer"), LAYERWISE_OFFLOAD)

    def test_auto_sizes_the_dit_at_the_precision_it_loads_in(self):
        # 16B parameters fit a 48 GB card in BF16 but not in FP32
        for pipeline_config, kwargs in (
            (WanI2V480PConfig(dit_precision="fp32"), {}),
            (WanI2V480PConfig(), {"component_precisions": {"dit": "fp32"}}),
        ):
            with self.subTest(kwargs=kwargs):
                args = self._from_dict_with_pipeline_config(
                    pipeline_config,
                    memory_gb=48,
                    dit_parameter_count=16_000_000_000,
                    kwargs={
                        "model_path": "Wan-AI/Wan2.1-I2V-14B-480P-Diffusers",
                        "performance_mode": "auto",
                        **kwargs,
                    },
                )

                self.assertEqual(args.layerwise_offload_components[0], "dit")

    def test_auto_sizes_a_dit_whose_config_has_no_precision_field(self):
        args = self._from_dict_with_pipeline_config(
            SanaWMPipelineConfig(),
            memory_gb=24,
            dit_parameter_count=16_000_000_000,
            kwargs={
                "model_path": "/models/SANA-WM-Diffusers",
                "performance_mode": "auto",
            },
        )

        self.assertEqual(args.layerwise_offload_components[0], "dit")

    def test_auto_does_not_size_a_dit_it_cannot_or_need_not_size(self):
        for pipeline_config, memory_gb, model_path in (
            # above the model's keep-resident threshold
            (WanI2V480PConfig(), 80, "Wan-AI/Wan2.1-I2V-14B-480P-Diffusers"),
            # an overlay's source repo
            (SanaWMPipelineConfig(), 24, "Efficient-Large-Model/SANA-WM_bidirectional"),
        ):
            with self.subTest(model_path=model_path):
                sizer = Mock(return_value=40_000_000_000)
                args = self._from_dict_with_pipeline_config(
                    pipeline_config,
                    memory_gb=memory_gb,
                    dit_parameter_count=sizer,
                    kwargs={"model_path": model_path, "performance_mode": "auto"},
                )

                sizer.assert_not_called()
                self.assertNotIn("dit", args.layerwise_offload_components or [])

    def test_auto_keeps_the_dit_placement_when_streaming_is_not_needed(self):
        for memory_gb, params, kwargs in (
            (24, 1_400_000_000, {}),
            (48, 16_000_000_000, {}),
            (24, None, {}),
            (24, 16_000_000_000, {"num_gpus": 2, "tp_size": 2}),
            (24, 16_000_000_000, {"quantization": "fp8"}),
            (24, 16_000_000_000, {"component_quantizations": {"transformer": "fp8"}}),
        ):
            with self.subTest(memory_gb=memory_gb, params=params, **kwargs):
                args = self._from_dict_with_pipeline_config(
                    WanI2V480PConfig(),
                    memory_gb=memory_gb,
                    dit_parameter_count=params,
                    kwargs={
                        "model_path": "Wan-AI/Wan2.1-I2V-14B-480P-Diffusers",
                        "performance_mode": "auto",
                        **kwargs,
                    },
                )

                self.assertNotIn("dit", args.layerwise_offload_components or [])

    def test_memory_wan_layerwise_offload_is_enabled_without_fsdp(self):
        args = self._from_dict_with_pipeline_config(
            WanT2V480PConfig(),
            kwargs={"performance_mode": "memory"},
        )

        self._assert_offload(
            args,
            use_fsdp_inference=False,
            dit_cpu_offload=True,
            text_encoder_cpu_offload=False,
            image_encoder_cpu_offload=False,
            layerwise=["dit", "text_encoder", "image_encoder", "vae"],
        )

    def test_auto_wan_layerwise_offload_does_not_disable_explicit_fsdp(self):
        args = self._from_dict_with_pipeline_config(
            WanT2V480PConfig(),
            kwargs={
                "model_path": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
                "num_gpus": 2,
                "performance_mode": "auto",
                "use_fsdp_inference": True,
            },
        )

        self.assertEqual(
            args.layerwise_offload_components,
            ["text_encoder", "image_encoder", "vae"],
        )
        self.assertTrue(args.use_fsdp_inference)

    def test_explicit_multi_gpu_fsdp_keeps_the_dit_out_of_component_offload(self):
        """Explicit multi-GPU FSDP shards the DiT unless its placement is set explicitly."""
        for dit_cpu_offload in (None, True):
            with self.subTest(dit_cpu_offload=dit_cpu_offload):
                kwargs = {
                    "model_path": "Wan-AI/Wan2.1-I2V-14B-480P-Diffusers",
                    "num_gpus": 2,
                    "performance_mode": "auto",
                    "use_fsdp_inference": True,
                }
                if dit_cpu_offload is not None:
                    kwargs["dit_cpu_offload"] = dit_cpu_offload
                args = self._from_dict_with_pipeline_config(
                    WanI2V480PConfig(), memory_gb=24, kwargs=kwargs
                )

                self.assertTrue(args.use_fsdp_inference)
                self.assertEqual(args.dit_cpu_offload, dit_cpu_offload is True)
                self.assertEqual(
                    args.should_use_fsdp_for_component("transformer"),
                    dit_cpu_offload is None,
                )

    def test_explicit_fsdp_keeps_the_dit_offload_default_where_it_cannot_shard(self):
        for kwargs in (
            {"dp_size": 2},
            {"transformer_weights_path": "/models/wan-14b-q4.gguf"},
        ):
            with self.subTest(**kwargs):
                args = self._from_dict_with_pipeline_config(
                    WanI2V480PConfig(),
                    memory_gb=24,
                    kwargs={
                        "model_path": "Wan-AI/Wan2.1-I2V-14B-480P-Diffusers",
                        "num_gpus": 2,
                        "performance_mode": "auto",
                        "use_fsdp_inference": True,
                        **kwargs,
                    },
                )

                self.assertTrue(args.dit_cpu_offload)

    def test_auto_wan_layerwise_offload_preserves_explicit_dit_cpu_offload(self):
        args = self._from_dict_with_pipeline_config(
            WanT2V480PConfig(),
            kwargs={
                "model_path": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
                "performance_mode": "auto",
                "dit_cpu_offload": True,
            },
        )

        self.assertTrue(args.dit_cpu_offload)
        self.assertEqual(
            args.layerwise_offload_components,
            ["text_encoder", "image_encoder", "vae"],
        )

    def test_auto_mova_layerwise_offload_adds_dit_below_memory_threshold(self):
        args = self._from_dict_with_pipeline_config(
            MOVAPipelineConfig(),
            kwargs={
                "model_path": "OpenMOSS-Team/MOVA-360p",
                "performance_mode": "auto",
            },
        )

        self.assertTrue(args.dit_cpu_offload)
        self.assertEqual(
            args.layerwise_offload_components,
            ["dit", "text_encoder", "image_encoder", "vae"],
        )

    def test_auto_mova_keeps_dit_resident_at_memory_threshold(self):
        args = self._from_dict_with_pipeline_config(
            MOVAPipelineConfig(),
            memory_gb=140,
            kwargs={
                "model_path": "OpenMOSS-Team/MOVA-360p",
                "performance_mode": "auto",
            },
        )

        self.assertFalse(args.dit_cpu_offload)
        self.assertEqual(
            args.layerwise_offload_components,
            ["text_encoder", "image_encoder"],
        )

    def test_auto_cosmos3_keeps_dit_resident_on_high_memory_gpu(self):
        args = self._from_dict_with_pipeline_config(
            Cosmos3Config(model_path="nvidia/Cosmos3-Nano"),
            available_memory_gb=95,
            kwargs={
                "model_path": "nvidia/Cosmos3-Nano",
                "performance_mode": "auto",
            },
        )

        self.assertFalse(args.dit_cpu_offload)
        self.assertFalse(args.vae_cpu_offload)
        self.assertEqual(
            args.layerwise_offload_components,
            ["text_encoder", "image_encoder"],
        )

    def test_auto_cosmos3_offloads_dit_below_resident_threshold(self):
        args = self._from_dict_with_pipeline_config(
            Cosmos3Config(model_path="nvidia/Cosmos3-Nano"),
            available_memory_gb=85,
            kwargs={
                "model_path": "nvidia/Cosmos3-Nano",
                "performance_mode": "auto",
            },
        )

        self.assertTrue(args.dit_cpu_offload)
        self.assertFalse(args.vae_cpu_offload)

    def test_auto_cosmos3_nano_streams_a_dit_that_overflows_the_card(self):
        """With no placement flags, Cosmos3-Nano OOMed on every request with 24 GiB
        free and on the default video request with 32 GiB free."""
        for memory_gb in (24, 32):
            with self.subTest(memory_gb=memory_gb):
                args = self._from_dict_with_pipeline_config(
                    Cosmos3Config(model_path="nvidia/Cosmos3-Nano"),
                    memory_gb=memory_gb,
                    dit_parameter_count=15_200_000_000,
                    kwargs={
                        "model_path": "nvidia/Cosmos3-Nano",
                        "performance_mode": "auto",
                    },
                )

                self.assertEqual(args.residency_mode("transformer"), LAYERWISE_OFFLOAD)

    def test_auto_cosmos3_super_keeps_dit_resident_on_high_memory_gpu(self):
        # Super is a single-DiT pipeline like Nano, so above the threshold the
        # component-offload round trip is pure per-request copy cost.
        args = self._from_dict_with_pipeline_config(
            Cosmos3Config(model_path="nvidia/Cosmos3-Super"),
            available_memory_gb=139,
            kwargs={
                "model_path": "nvidia/Cosmos3-Super",
                "performance_mode": "auto",
            },
        )

        self.assertFalse(args.dit_cpu_offload)
        self.assertFalse(args.vae_cpu_offload)

    def test_auto_cosmos3_super_offloads_dit_below_resident_threshold(self):
        args = self._from_dict_with_pipeline_config(
            Cosmos3Config(model_path="nvidia/Cosmos3-Super"),
            available_memory_gb=100,
            kwargs={
                "model_path": "nvidia/Cosmos3-Super",
                "performance_mode": "auto",
            },
        )

        self.assertTrue(args.dit_cpu_offload)
        self.assertFalse(args.vae_cpu_offload)

    def test_memory_sana_wm_layerwise_offload_adds_dit(self):
        args = self._from_dict_with_pipeline_config(
            SanaWMPipelineConfig(),
            kwargs={
                "model_path": "Efficient-Large-Model/SANA-WM_bidirectional",
                "performance_mode": "memory",
            },
        )

        self.assertEqual(
            args.layerwise_offload_components,
            ["dit", "text_encoder", "image_encoder", "vae"],
        )

    def test_auto_fastwan_keeps_dit_resident_on_h100(self):
        args = self._from_dict_with_pipeline_config(
            FastWan2_2_TI2V_5B_Config(),
            available_memory_gb=72,
            kwargs={
                "model_path": "FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers",
                "performance_mode": "auto",
            },
        )

        self.assertFalse(args.dit_cpu_offload)
        self.assertEqual(
            args.layerwise_offload_components,
            ["text_encoder", "image_encoder", "vae"],
        )

    def test_auto_fastwan_offloads_dit_below_resident_threshold(self):
        args = self._from_dict_with_pipeline_config(
            FastWan2_2_TI2V_5B_Config(),
            memory_gb=48,
            kwargs={
                "model_path": "FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers",
                "performance_mode": "auto",
            },
        )

        self.assertTrue(args.dit_cpu_offload)

    def test_auto_fast_hunyuan_keeps_dit_resident_on_h100(self):
        args = self._from_dict_with_pipeline_config(
            FastHunyuanConfig(),
            available_memory_gb=72,
            kwargs={
                "model_path": "FastVideo/FastHunyuan-diffusers",
                "performance_mode": "auto",
            },
        )

        self.assertFalse(args.dit_cpu_offload)
        self.assertFalse(args.vae_cpu_offload)

    def test_auto_fast_hunyuan_offloads_dit_below_resident_threshold(self):
        args = self._from_dict_with_pipeline_config(
            FastHunyuanConfig(),
            memory_gb=48,
            kwargs={
                "model_path": "FastVideo/FastHunyuan-diffusers",
                "performance_mode": "auto",
            },
        )

        self.assertTrue(args.dit_cpu_offload)

    def test_auto_turbo_wan_keeps_dit_resident_on_h100(self):
        args = self._from_dict_with_pipeline_config(
            TurboWanT2V480PConfig(),
            kwargs={
                "model_path": "IPostYellow/TurboWan2.1-T2V-1.3B-Diffusers",
                "performance_mode": "auto",
            },
        )

        self.assertFalse(args.dit_cpu_offload)
        self.assertEqual(
            args.layerwise_offload_components,
            ["text_encoder", "image_encoder", "vae"],
        )

    def test_explicit_fastwan_dit_layerwise_still_selects_dit_group(self):
        args = self._from_dict_with_pipeline_config(
            FastWan2_2_TI2V_5B_Config(),
            kwargs={
                "model_path": "FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers",
                "dit_layerwise_offload": True,
            },
        )

        self.assertTrue(args.dit_cpu_offload)
        self.assertEqual(args.layerwise_offload_components, ["dit"])

    def test_auto_multi_gpu_wan_uses_layerwise_offload_without_cfg(self):
        with patch.object(ServerArgs, "_model_default_uses_cfg", return_value=False):
            args = self._from_dict_with_pipeline_config(
                WanT2V480PConfig(),
                kwargs={
                    "model_path": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
                    "num_gpus": 2,
                    "performance_mode": "auto",
                },
            )

        self._assert_offload(
            args,
            use_fsdp_inference=False,
            enable_cfg_parallel=False,
            dit_cpu_offload=False,
            text_encoder_cpu_offload=False,
            image_encoder_cpu_offload=False,
            layerwise=["text_encoder", "image_encoder", "vae"],
        )

    def test_explicit_multi_gpu_dit_layerwise_only_selects_dit_group(self):
        with patch(
            "sglang.multimodal_gen.registry.maybe_download_model_index",
            return_value={"_class_name": "MOVAPipeline"},
        ):
            args = self._from_dict_with_pipeline_config(
                MOVAPipelineConfig(),
                kwargs={
                    "model_path": "OpenMOSS-Team/MOVA-360p",
                    "num_gpus": 2,
                    "dit_layerwise_offload": True,
                },
            )

        self._assert_offload(
            args,
            use_fsdp_inference=False,
            dit_cpu_offload=True,
            text_encoder_cpu_offload=True,
            image_encoder_cpu_offload=True,
            layerwise=["dit"],
        )

    def test_auto_multi_gpu_ltx_replaces_component_cpu_offload_with_resident_dit(self):
        args = self._from_dict_with_pipeline_config(
            LTX2PipelineConfig(),
            available_memory_gb=76,
            kwargs={
                "model_path": "Lightricks/LTX-2",
                "num_gpus": 2,
                "pipeline_class_name": "LTX2TwoStagePipeline",
            },
        )

        self._assert_offload(
            args,
            use_fsdp_inference=False,
            dit_cpu_offload=False,
            text_encoder_cpu_offload=False,
            image_encoder_cpu_offload=False,
            layerwise=["text_encoder", "image_encoder", "vae"],
        )

    def test_auto_high_memory_ltx23_resident_keeps_aux_components_resident(self):
        args = self._from_dict_with_pipeline_config(
            LTX2PipelineConfig(),
            memory_gb=140,
            available_memory_gb=134,
            kwargs={
                "model_path": "Lightricks/LTX-2.3",
                "num_gpus": 2,
                "pipeline_class_name": "LTX2TwoStagePipeline",
            },
        )

        self._assert_offload(
            args,
            ltx2_two_stage_device_mode="resident",
            use_fsdp_inference=False,
            dit_cpu_offload=False,
            text_encoder_cpu_offload=False,
            image_encoder_cpu_offload=False,
            vae_cpu_offload=False,
            layerwise=None,
        )

    def test_auto_ltx2_two_stage_device_mode_follows_device_memory(self):
        """The default follows total memory only. A 96 GiB GH200 has "H200" in
        its device name and used to get both stage DiTs resident."""
        for device_name, memory_gb, mode in (
            ("NVIDIA H200", 140, "resident"),
            ("Test CUDA", 80, "original"),
            ("NVIDIA GH200 480GB", 96, "original"),
        ):
            with self.subTest(device_name=device_name, memory_gb=memory_gb):
                args = self._from_dict_with_pipeline_config(
                    LTX2PipelineConfig(),
                    memory_gb=memory_gb,
                    device_name=device_name,
                    kwargs={
                        "model_path": "Lightricks/LTX-2",
                        "num_gpus": 2,
                        "pipeline_class_name": "LTX2TwoStagePipeline",
                    },
                )
                self.assertEqual(args.ltx2_two_stage_device_mode, mode)

    def test_auto_high_memory_ltx23_original_keeps_default_layerwise_components(self):
        args = self._from_dict_with_pipeline_config(
            LTX2PipelineConfig(),
            memory_gb=140,
            available_memory_gb=134,
            kwargs={
                "model_path": "Lightricks/LTX-2.3",
                "num_gpus": 2,
                "pipeline_class_name": "LTX2TwoStagePipeline",
                "ltx2_two_stage_device_mode": "original",
            },
        )

        self.assertEqual(
            args.layerwise_offload_components,
            ["text_encoder", "image_encoder", "vae"],
        )

    def test_ltx23_snapshot_device_mode_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Expected one of"):
            self._from_dict_with_pipeline_config(
                LTX2PipelineConfig(),
                memory_gb=140,
                available_memory_gb=134,
                kwargs={
                    "model_path": "Lightricks/LTX-2.3",
                    "num_gpus": 2,
                    "pipeline_class_name": "LTX2TwoStagePipeline",
                    "ltx2_two_stage_device_mode": "snapshot",
                },
            )

    def test_explicit_layerwise_components_preserved_in_ltx23_resident(self):
        args = self._from_dict_with_pipeline_config(
            LTX2PipelineConfig(),
            memory_gb=140,
            available_memory_gb=134,
            kwargs={
                "model_path": "Lightricks/LTX-2.3",
                "num_gpus": 2,
                "pipeline_class_name": "LTX2TwoStagePipeline",
                "layerwise_offload_components": ["text_encoder"],
            },
        )

        self.assertEqual(args.ltx2_two_stage_device_mode, "resident")
        self.assertEqual(args.layerwise_offload_components, ["text_encoder"])

    def test_auto_multi_gpu_qwen_keeps_vae_resident_with_cfg(self):
        args = self._qwen_image_args(
            kwargs={
                "model_path": "Qwen/Qwen-Image",
                "num_gpus": 2,
                "performance_mode": "auto",
            }
        )

        # 80gb > image threshold (45gb): vae and dit stay resident, while the
        # large encoders use layerwise offload.
        self._assert_offload(
            args,
            use_fsdp_inference=False,
            enable_cfg_parallel=True,
            dit_cpu_offload=False,
            vae_cpu_offload=False,
            layerwise=["text_encoder", "image_encoder"],
        )

    def test_explicit_kv_gather_degree_limits_auto_cfg_parallel(self):
        # kv_gather_degree must equal the SP group left after CFG parallel.
        qwen = (QwenImagePipelineConfig, "Qwen/Qwen-Image")
        # SANA-WM also takes the automatic FSDP policy
        sana_wm = (SanaWMPipelineConfig, "Efficient-Large-Model/SANA-WM_bidirectional")
        cases = (
            (*qwen, 4, 4, False, False),
            (*qwen, 4, 2, True, False),
            (*sana_wm, 2, 2, False, True),
            (*sana_wm, 4, 2, True, True),
        )
        for config_cls, model_path, num_gpus, kv_gather_degree, cfg, fsdp in cases:
            with self.subTest(
                model_path=model_path, num_gpus=num_gpus, kv_gather=kv_gather_degree
            ):
                args = self._from_dict_with_pipeline_config(
                    config_cls(),
                    kwargs={
                        "model_path": model_path,
                        "num_gpus": num_gpus,
                        "kv_gather_degree": kv_gather_degree,
                        "performance_mode": "auto",
                    },
                )

                self.assertEqual(args.enable_cfg_parallel, cfg)
                self.assertEqual(args.use_fsdp_inference, fsdp)
                self.assertEqual(args.sp_degree, kv_gather_degree)

    def test_auto_multi_gpu_zimage_base_prefers_fsdp(self):
        args = self._from_dict_with_pipeline_config(
            ZImagePipelineConfig(),
            kwargs={
                "model_path": "Tongyi-MAI/Z-Image",
                "num_gpus": 2,
                "performance_mode": "auto",
            },
        )

        self.assertTrue(args.use_fsdp_inference)
        self.assertTrue(args.enable_cfg_parallel)

    def test_auto_multi_gpu_zimage_turbo_skips_fsdp(self):
        args = self._from_dict_with_pipeline_config(
            ZImagePipelineConfig(),
            kwargs={
                "model_path": "Tongyi-MAI/Z-Image-Turbo",
                "num_gpus": 2,
                "performance_mode": "auto",
            },
        )

        self.assertFalse(args.use_fsdp_inference)
        self.assertFalse(args.enable_cfg_parallel)

    def test_auto_multi_gpu_qwen_preserves_explicit_fsdp_false(self):
        args = self._qwen_image_args(
            kwargs={
                "model_path": "Qwen/Qwen-Image",
                "num_gpus": 2,
                "performance_mode": "auto",
                "use_fsdp_inference": False,
            }
        )

        # Explicit FSDP selection must not freeze unrelated, implicit DiT
        # residency decisions on a high-memory GPU; the layerwise filter still
        # drops VAE (kept resident) while encoders stay offloaded.
        self._assert_offload(
            args,
            use_fsdp_inference=False,
            enable_cfg_parallel=True,
            dit_cpu_offload=False,
            vae_cpu_offload=False,
            layerwise=["text_encoder", "image_encoder"],
        )

    def test_auto_multi_gpu_qwen_skips_fsdp_when_available_memory_is_low(self):
        args = self._qwen_image_args(
            memory_gb=50,
            kwargs={
                "model_path": "Qwen/Qwen-Image",
                "num_gpus": 2,
                "performance_mode": "auto",
            },
        )

        # 50gb still > image threshold (45gb): vae and dit stay resident, while
        # the encoders remain offloaded; qwen does not opt into auto fsdp.
        self._assert_offload(
            args,
            use_fsdp_inference=False,
            enable_cfg_parallel=True,
            dit_cpu_offload=False,
            vae_cpu_offload=False,
            layerwise=["text_encoder", "image_encoder"],
        )

    def test_auto_multi_gpu_qwen_uses_selected_gpu_min_available_memory(self):
        # num_gpus counts every node, but each node probes only its own GPUs;
        # probing past them fails with an invalid device id on node rank > 0.
        multi_node = {
            "num_gpus": 4,
            "nnodes": 2,
            "node_rank": 1,
            "dist_init_addr": "127.0.0.1:5000",
        }
        for nodes_kwargs in ({"num_gpus": 2}, multi_node):
            with self.subTest(**nodes_kwargs):
                args = self._qwen_image_args(
                    available_memory_gb={0: 50, 1: 80},
                    kwargs={
                        "model_path": "Qwen/Qwen-Image",
                        "performance_mode": "auto",
                        **nodes_kwargs,
                    },
                )

                self.assertFalse(args.use_fsdp_inference)
                self.assertTrue(args.enable_cfg_parallel)

    def test_free_memory_is_read_on_the_gpus_launch_server_assigns(self):
        from sglang.multimodal_gen.runtime.server_args.auto_tune import (
            ServerArgsAutoTuner,
        )

        cases = (
            # stage_role, disagg_role, expected device ids
            (None, RoleType.MONOLITHIC, [0, 1]),
            ("denoiser", RoleType.MONOLITHIC, [1, 2]),
            (None, RoleType.DENOISER, [1, 2]),
        )
        for stage_role, disagg_role, device_ids in cases:
            with self.subTest(stage_role=stage_role, disagg_role=disagg_role):
                server_args = SimpleNamespace(
                    base_gpu_id=1,
                    num_gpus=2,
                    nnodes=1,
                    stage_role=stage_role,
                    disagg_role=disagg_role,
                )
                tuner = SimpleNamespace(server_args=server_args)
                self.assertEqual(
                    list(ServerArgsAutoTuner._local_device_ids(tuner)), device_ids
                )

    def test_auto_multi_gpu_qwen_keeps_vae_resident_with_headroom(self):
        args = self._qwen_image_args(
            available_memory_gb={0: 72, 1: 80},
            kwargs={
                "model_path": "Qwen/Qwen-Image",
                "num_gpus": 2,
                "performance_mode": "auto",
            },
        )

        # min available across selected gpus is 72gb > image threshold (45gb):
        # vae and dit stay resident, while the encoders remain offloaded.
        self._assert_offload(
            args,
            use_fsdp_inference=False,
            enable_cfg_parallel=True,
            dit_cpu_offload=False,
            vae_cpu_offload=False,
            layerwise=["text_encoder", "image_encoder"],
        )

    def test_auto_minimax_h3_keeps_large_components_resident_with_headroom(self):
        args = self._from_dict_with_pipeline_config(
            MiniMaxH3PipelineConfig(),
            memory_gb=141,
            available_memory_gb=130,
            kwargs={
                "model_path": "MiniMaxAI/MiniMax-H3",
                "num_gpus": 8,
                "ulysses_degree": 8,
                "performance_mode": "auto",
            },
        )

        self.assertFalse(args.dit_cpu_offload)
        self.assertFalse(args.text_encoder_cpu_offload)
        self.assertFalse(args.vae_cpu_offload)
        self.assertNotIn("text_encoder", args.layerwise_offload_components or [])
        self.assertNotIn("vae", args.layerwise_offload_components or [])

    def test_auto_minimax_h3_keeps_memory_policy_below_residency_threshold(self):
        args = self._from_dict_with_pipeline_config(
            MiniMaxH3PipelineConfig(),
            memory_gb=96,
            available_memory_gb=90,
            kwargs={
                "model_path": "MiniMaxAI/MiniMax-H3",
                "num_gpus": 8,
                "ulysses_degree": 8,
                "performance_mode": "auto",
            },
        )

        self.assertTrue(args.dit_cpu_offload)
        self.assertIn("text_encoder", args.layerwise_offload_components or [])
        self.assertIn("vae", args.layerwise_offload_components or [])

    def test_memory_minimax_h3_combines_fsdp_with_aux_layerwise_offload(self):
        args = self._from_dict_with_pipeline_config(
            MiniMaxH3PipelineConfig(),
            kwargs={
                "model_path": "MiniMaxAI/MiniMax-H3",
                "num_gpus": 8,
                "ulysses_degree": 8,
                "performance_mode": "memory",
                "use_fsdp_inference": True,
            },
        )

        self.assertTrue(args.use_fsdp_inference)
        self.assertFalse(args.dit_cpu_offload)
        self.assertFalse(args.dit_layerwise_offload)
        self.assertIn("text_encoder", args.layerwise_offload_components or [])
        self.assertIn("vae", args.layerwise_offload_components or [])
        self.assertFalse(args.vae_cpu_offload)
        self.assertEqual(args.residency_mode("vae"), LAYERWISE_OFFLOAD)

    def test_minimax_h3_memory_mode_keeps_one_vae_tile_per_forward(self):
        for pipeline_cls, mode, expected in (
            (MiniMaxH3PipelineConfig, "speed", (64, 1)),
            (MiniMaxH3PipelineConfig, "memory", (1, 1)),
            (FastH3PipelineConfig, "speed", (0, 1)),
            (FastH3PipelineConfig, "memory", (1, 1)),
        ):
            config = pipeline_cls()
            self._from_dict_with_pipeline_config(
                config,
                kwargs={
                    "model_path": "MiniMaxAI/MiniMax-H3",
                    "num_gpus": 4,
                    "ulysses_degree": 4,
                    "performance_mode": mode,
                },
            )
            self.assertEqual(
                (config.vae_config.decoder_tile_batch, config.vae_config.window_batch),
                expected,
                (pipeline_cls.__name__, mode),
            )

    def test_minimax_h3_rejects_explicit_cfg_parallel(self):
        with self.assertRaisesRegex(
            ValueError, "MiniMaxH3PipelineConfig does not support CFG parallelism"
        ):
            self._from_dict_with_pipeline_config(
                MiniMaxH3PipelineConfig(),
                kwargs={
                    "model_path": "MiniMaxAI/MiniMax-H3",
                    "num_gpus": 4,
                    "cfg_parallel_degree": 2,
                },
            )

    def test_speed_mode_single_gpu_disables_offload(self):
        args = self._qwen_image_args(
            kwargs={"model_path": "Qwen/Qwen-Image", "performance_mode": "speed"}
        )

        self._assert_offload(
            args,
            performance_mode="speed",
            use_fsdp_inference=False,
            dit_cpu_offload=False,
            text_encoder_cpu_offload=False,
            image_encoder_cpu_offload=False,
        )
        self.assertFalse(args.layerwise_offload_components)

    def test_speed_mode_preserves_explicit_offload(self):
        args = self._qwen_image_args(
            kwargs={
                "model_path": "Qwen/Qwen-Image",
                "performance_mode": "speed",
                "dit_cpu_offload": True,
            }
        )

        self.assertEqual(args.performance_mode, "speed")
        self.assertTrue(args.dit_cpu_offload)
        self.assertFalse(args.text_encoder_cpu_offload)
        self.assertFalse(args.image_encoder_cpu_offload)

    def test_speed_mode_keeps_torch_compile_off_by_default(self):
        args = self._qwen_image_args(
            kwargs={"model_path": "Qwen/Qwen-Image", "performance_mode": "speed"}
        )

        self.assertFalse(args.enable_torch_compile)

    def test_speed_mode_preserves_explicit_torch_compile_setting(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                args = self._qwen_image_args(
                    kwargs={
                        "model_path": "Qwen/Qwen-Image",
                        "performance_mode": "speed",
                        "enable_torch_compile": enabled,
                    }
                )

                self.assertEqual(args.enable_torch_compile, enabled)

    def test_speed_mode_honors_model_torch_compile_opt_in(self):
        with patch.object(
            QwenImagePipelineConfig,
            "get_model_deployment_config",
            return_value=ModelDeploymentConfig(
                speed_mode_enable_torch_compile_by_default=True
            ),
        ):
            args = self._qwen_image_args(
                kwargs={"model_path": "Qwen/Qwen-Image", "performance_mode": "speed"}
            )

        self.assertTrue(args.enable_torch_compile)

    def test_speed_mode_uses_minimax_h3_compile_policy(self):
        for explicit, expected in ((None, False), (True, True)):
            kwargs = {
                "model_path": "MiniMaxAI/MiniMax-H3",
                "performance_mode": "speed",
            }
            if explicit is not None:
                kwargs["enable_torch_compile"] = explicit
            with self.subTest(explicit=explicit):
                args = self._from_dict_with_pipeline_config(
                    MiniMaxH3PipelineConfig(), kwargs=kwargs
                )
                self.assertEqual(args.enable_torch_compile, expected)

    def test_auto_mode_leaves_torch_compile_off(self):
        args = self._qwen_image_args(
            kwargs={"model_path": "Qwen/Qwen-Image", "performance_mode": "auto"}
        )

        self.assertFalse(args.enable_torch_compile)

    def test_memory_mode_wan_uses_layerwise_offload(self):
        args = self._from_dict_with_pipeline_config(
            WanT2V480PConfig(),
            kwargs={
                "model_path": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
                "performance_mode": "memory",
            },
        )

        self._assert_offload(
            args,
            use_fsdp_inference=False,
            dit_cpu_offload=True,
            text_encoder_cpu_offload=False,
            image_encoder_cpu_offload=False,
            layerwise=["dit", "text_encoder", "image_encoder", "vae"],
        )

    def test_memory_mode_preserves_explicit_fsdp(self):
        args = self._from_dict_with_pipeline_config(
            WanT2V480PConfig(),
            kwargs={
                "model_path": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
                "num_gpus": 2,
                "performance_mode": "memory",
                "use_fsdp_inference": True,
            },
        )

        self._assert_offload(
            args,
            use_fsdp_inference=True,
            dit_cpu_offload=False,
            layerwise=["text_encoder", "image_encoder", "vae"],
        )

    def test_invalid_performance_mode_raises(self):
        with self.assertRaises(ValueError):
            self._qwen_image_args(kwargs={"performance_mode": "turbo"})

    def test_cfg_parallel_cli_can_be_disabled_explicitly(self):
        server_args = _parse_server_args_cli(
            [
                "--model-path",
                "Qwen/Qwen-Image",
                "--num-gpus",
                "2",
                "--performance-mode",
                "auto",
                "--enable-cfg-parallel",
                "false",
            ]
        )

        self.assertFalse(server_args.use_fsdp_inference)
        self.assertFalse(server_args.enable_cfg_parallel)

    def test_ltx23_snapshot_device_mode_cli_is_rejected(self):
        parser = _make_cli_parser()
        argv = [
            "--model-path",
            "Lightricks/LTX-2.3",
            "--pipeline-class-name",
            "LTX2TwoStagePipeline",
            "--ltx2-two-stage-device-mode",
            "snapshot",
        ]

        with self.assertRaises(SystemExit):
            parser.parse_known_args(argv)


class TestBreakableCudaGraphDefault(_CudaPlatformTestCase):
    """Unset BCG turns on only where the served path keeps fixed DiT weights."""

    LTX2_TWO_STAGE_SERVE = {
        "model_path": "Lightricks/LTX-2",
        "num_gpus": 2,
        "pipeline_class_name": "LTX2TwoStagePipeline",
        "enable_cfg_parallel": True,
        "warmup_mode": "server",
    }

    def _resolve(
        self,
        *,
        memory_gb=141,
        available_memory_gb=139,
        device_name="NVIDIA H200",
        **overrides,
    ):
        with (
            patch.object(
                current_platform, "device_shares_host_memory", return_value=False
            ),
            patch.object(current_platform, "get_device_name", return_value=device_name),
        ):
            return TestOffloadDefaults._from_dict_with_pipeline_config(
                self,
                LTX2PipelineConfig(),
                memory_gb=memory_gb,
                available_memory_gb=available_memory_gb,
                kwargs={**self.LTX2_TWO_STAGE_SERVE, **overrides},
            )

    def test_flagless_ltx2_two_stage_serving_captures_the_model_default(self):
        args = self._resolve()
        self.assertTrue(args.enable_breakable_cuda_graph)
        self.assertEqual(args.warmup_resolutions, ["768x512"])
        self.assertEqual(args.warmup_mode, "server")

    def test_ltx23_needs_both_stage_dits_resident(self):
        resident = self._resolve(model_path="Lightricks/LTX-2.3")
        self.assertEqual(resident.ltx2_two_stage_device_mode, "resident")
        self.assertTrue(resident.enable_breakable_cuda_graph)

        original = self._resolve(
            model_path="Lightricks/LTX-2.3", ltx2_two_stage_device_mode="original"
        )
        self.assertFalse(original.enable_breakable_cuda_graph)

    def test_ltx25_distilled_two_stage_serving_turns_bcg_on(self):
        args = self._resolve(
            model_path="Lightricks/LTX-2.5-Diffusers", enable_cfg_parallel=False
        )
        self.assertTrue(args.enable_breakable_cuda_graph)
        # the two-stage request takes the output size, not LTX-2.5's 960x544 stage 1
        self.assertEqual(args.warmup_resolutions, ["1920x1088"])

    def test_gates_keep_unset_bcg_off(self):
        cases = {
            "explicit off": {"enable_breakable_cuda_graph": False},
            "offline run": {"warmup_mode": None},
            "request warmup": {"warmup_mode": "request"},
            "memory mode": {"performance_mode": "memory"},
            "manual mode": {"performance_mode": "manual"},
            "torch.compile": {"enable_torch_compile": True},
            "dynamic batching": {"batching_max_size": 2},
            "startup LoRA": {"lora_path": "/loras/style.safetensors"},
            "ComfyUI": {"comfyui_mode": True},
            "one-stage pipeline": {"pipeline_class_name": "LTX2Pipeline"},
            "HQ pipeline": {"pipeline_class_name": "LTX2TwoStageHQPipeline"},
            "unvalidated checkpoint": {"model_path": "/models/custom-ltx"},
            "DiT layerwise offload": {"dit_layerwise_offload": True},
            "DiT component offload": {"dit_cpu_offload": True},
            "DiT residency selector": {
                "component_residency": ["transformer=layerwise-offload"]
            },
            # below LTX-2's keep-resident threshold auto component-offloads the DiT
            "low free memory": {"available_memory_gb": 60},
            # the DiT stays resident, but capture outgrows a speed-mode 80 GB card
            "80 GB card": {
                "memory_gb": 80,
                "available_memory_gb": 79,
                "device_name": "NVIDIA H100 80GB HBM3",
            },
        }
        for name, overrides in cases.items():
            with self.subTest(name):
                self.assertFalse(self._resolve(**overrides).enable_breakable_cuda_graph)

    def test_platform_gates(self):
        args = self._resolve(enable_breakable_cuda_graph=False)
        with patch.object(
            current_platform, "get_device_total_memory", return_value=141 * 1024**3
        ):
            with patch.object(
                current_platform, "device_shares_host_memory", return_value=False
            ):
                self.assertTrue(args._breakable_cuda_graph_default())
                # ROCm answers torch.cuda.is_available() but not the platform check
                with patch.object(current_platform, "is_cuda", return_value=False):
                    self.assertFalse(args._breakable_cuda_graph_default())
            with patch.object(
                current_platform, "device_shares_host_memory", return_value=True
            ):
                self.assertFalse(args._breakable_cuda_graph_default())

    def test_explicit_enable_elsewhere_is_unchanged(self):
        args = self._resolve(enable_breakable_cuda_graph=True, warmup_mode=None)
        self.assertTrue(args.enable_breakable_cuda_graph)
        self.assertEqual(args.warmup_mode, "server")


class TestKVGatherDegree(unittest.TestCase):
    def test_sp2_defaults_to_kv_gather(self):
        args = _from_dict_without_model_resolution(
            {
                "model_path": "/fake",
                "num_gpus": 2,
                "performance_mode": "manual",
            }
        )

        self.assertEqual(args.kv_gather_degree, 2)
        self.assertTrue(args.sp_split_auto)
        # gather rows occupy the contiguous inner SP dimension
        self.assertEqual(args.ulysses_degree, 2)
        self.assertEqual(args.sp_degree, 2)

    def test_higher_sp_defaults_to_ulysses(self):
        args = _from_dict_without_model_resolution(
            {
                "model_path": "/fake",
                "num_gpus": 4,
                "performance_mode": "manual",
            }
        )

        self.assertEqual(args.kv_gather_degree, 1)
        self.assertFalse(args.sp_split_auto)
        self.assertEqual(args.ulysses_degree, 4)

    def test_higher_sp_auto_factors_non_divisible_heads_via_gcd(self):
        # Non-divisible TP-local query heads auto-factor via u = gcd(local_q, sp):
        # 2D U x K when u > 1, 1D K=sp when u == 1.
        tp4_56h_cfg = PipelineConfig()
        tp4_56h_cfg.dit_config.arch_config.num_attention_heads = 56
        odd_cfg = PipelineConfig()
        odd_cfg.dit_config.arch_config.num_attention_heads = 15
        cases = (
            # Z-Image 30H on 4 GPUs -> gcd(30, 4) = 2 -> U=2 x K=2
            (ZImagePipelineConfig(), 4, 1, 4, 2, 2),
            # Z-Image 30H on 8 GPUs -> gcd(30, 8) = 2 -> U=2 x K=4
            (ZImagePipelineConfig(), 8, 1, 8, 2, 4),
            # SANA-WM 20H on 8 GPUs -> gcd(20, 8) = 4 -> U=4 x K=2
            (SanaWMPipelineConfig(), 8, 1, 8, 4, 2),
            # 56H with tp=4 -> local_q=14, sp=4 -> gcd(14, 4)=2 -> U=2 x K=2
            (tp4_56h_cfg, 16, 4, 4, 2, 2),
            # Odd 15H on 4 GPUs -> gcd(15, 4) = 1 -> 1D U=1 x K=4
            (odd_cfg, 4, 1, 4, 1, 4),
        )
        for cfg, num_gpus, tp_size, exp_sp, exp_u, exp_k in cases:
            with self.subTest(
                cfg=type(cfg).__name__, num_gpus=num_gpus, tp_size=tp_size
            ):
                args = _from_dict_without_model_resolution(
                    {
                        "model_path": "/fake",
                        "num_gpus": num_gpus,
                        "tp_size": tp_size,
                        "performance_mode": "manual",
                    },
                    cfg,
                )

                self.assertEqual(args.sp_degree, exp_sp)
                self.assertEqual(args.ulysses_degree, exp_u)
                self.assertEqual(args.kv_gather_degree, exp_k)
                self.assertTrue(args.sp_split_auto)
                self.assertEqual(args.ring_degree, 1)

    def test_higher_sp_keeps_ulysses_when_heads_divide(self):
        args = _from_dict_without_model_resolution(
            {"model_path": "/fake", "num_gpus": 3, "performance_mode": "manual"},
            ZImagePipelineConfig(),
        )

        self.assertEqual(args.kv_gather_degree, 1)
        self.assertEqual(args.ulysses_degree, 3)

    def test_explicit_ulysses_is_not_overridden(self):
        args = _from_dict_without_model_resolution(
            {
                "model_path": "/fake",
                "num_gpus": 2,
                "ulysses_degree": 2,
                "performance_mode": "manual",
            }
        )

        self.assertEqual(args.kv_gather_degree, 1)
        self.assertEqual(args.ulysses_degree, 2)

    def test_explicit_degree_is_not_auto(self):
        args = _from_dict_without_model_resolution(
            {
                "model_path": "/fake",
                "num_gpus": 2,
                "kv_gather_degree": 2,
                "performance_mode": "manual",
            }
        )

        self.assertEqual(args.kv_gather_degree, 2)
        self.assertFalse(args.sp_split_auto)

    def test_kv_gather_supports_tp(self):
        args = _from_dict_without_model_resolution(
            {
                "model_path": "/fake",
                "num_gpus": 4,
                "tp_size": 2,
                "sp_degree": 2,
                "kv_gather_degree": 2,
                "performance_mode": "manual",
            }
        )

        self.assertEqual(args.tp_size, 2)
        self.assertEqual(args.sp_degree, 2)
        self.assertEqual(args.kv_gather_degree, 2)

    def test_kv_gather_supports_fsdp(self):
        args = _from_dict_without_model_resolution(
            {
                "model_path": "/fake",
                "num_gpus": 2,
                "sp_degree": 2,
                "kv_gather_degree": 2,
                "use_fsdp_inference": True,
                "performance_mode": "manual",
            }
        )

        self.assertTrue(args.use_fsdp_inference)
        self.assertEqual(args.kv_gather_degree, 2)

    def test_kv_gather_composes_with_ulysses_and_rejects_ring(self):
        for num_gpus, ulysses, kv_gather in ((4, 2, 2), (8, 4, 2)):
            with self.subTest(num_gpus=num_gpus, ulysses=ulysses, kv_gather=kv_gather):
                args = _from_dict_without_model_resolution(
                    {
                        "model_path": "/fake",
                        "num_gpus": num_gpus,
                        "ulysses_degree": ulysses,
                        "kv_gather_degree": kv_gather,
                        "performance_mode": "manual",
                    }
                )
                self.assertEqual(args.sp_degree, num_gpus)
                self.assertEqual(args.ulysses_degree, ulysses)
                self.assertEqual(args.kv_gather_degree, kv_gather)
                self.assertEqual(args.ring_degree, 1)
                self.assertFalse(args.sp_split_auto)

        with self.assertRaisesRegex(ValueError, "must equal"):
            _from_dict_without_model_resolution(
                {
                    "model_path": "/fake",
                    "num_gpus": 2,
                    "ulysses_degree": 2,
                    "kv_gather_degree": 2,
                    "performance_mode": "manual",
                }
            )

        with self.assertRaisesRegex(ValueError, "does not compose with ring_degree"):
            _from_dict_without_model_resolution(
                {
                    "model_path": "/fake",
                    "num_gpus": 4,
                    "sp_degree": 4,
                    "ring_degree": 2,
                    "kv_gather_degree": 2,
                    "performance_mode": "manual",
                }
            )

    def test_custom_sp_pipelines_reject_partial_ulysses_and_explicit_kv_gather(self):
        from sglang.multimodal_gen.configs.pipeline_configs.magi2 import (
            Magi2BasePipelineConfig,
            Magi2PipelineConfig,
        )
        from sglang.multimodal_gen.configs.pipeline_configs.nomas import (
            NomasPipelineConfig,
        )
        from sglang.multimodal_gen.configs.pipeline_configs.wan import (
            Wan_Animate_2_14B_Config,
        )

        # MiniMax-H3 video DiT rejects both auto-2D (TP=4, SP=4 -> U=2, K=2)
        # and explicit K/V-gather.
        h3_cfg = MiniMaxH3PipelineConfig()
        for overrides in (
            {"num_gpus": 16, "tp_size": 4},
            {"num_gpus": 2, "kv_gather_degree": 2},
            {"num_gpus": 4, "ulysses_degree": 2, "kv_gather_degree": 2},
        ):
            with self.subTest(cfg="MiniMaxH3PipelineConfig", overrides=overrides):
                with self.assertRaisesRegex(ValueError, "K/V-gather"):
                    _from_dict_without_model_resolution(
                        {
                            "model_path": "/fake",
                            "performance_mode": "manual",
                            **overrides,
                        },
                        h3_cfg,
                    )

        # Wan-Animate-2 rejects explicit K/V-gather and 2D U x K, while allowing
        # the sp=2 auto-alias (where ulysses_degree == sp_degree == 2).
        wan_anim_cfg = Wan_Animate_2_14B_Config()
        for overrides in (
            {"num_gpus": 2, "kv_gather_degree": 2},
            {"num_gpus": 4, "ulysses_degree": 2, "kv_gather_degree": 2},
        ):
            with self.subTest(cfg="Wan_Animate_2_14B_Config", overrides=overrides):
                with self.assertRaisesRegex(NotImplementedError, "K/V-gather"):
                    _from_dict_without_model_resolution(
                        {
                            "model_path": "/fake",
                            "performance_mode": "manual",
                            **overrides,
                        },
                        wan_anim_cfg,
                    )
        wan_anim_sp2 = _from_dict_without_model_resolution(
            {"model_path": "/fake", "num_gpus": 2, "performance_mode": "manual"},
            wan_anim_cfg,
        )
        self.assertEqual(wan_anim_sp2.ulysses_degree, 2)
        self.assertEqual(wan_anim_sp2.kv_gather_degree, 2)

        # MAGI-2 preview and Nomas require full-SP Ulysses (ulysses == sp);
        # MAGI-2 base supports Ulysses x Ring (tp * ulysses * ring == num_gpus)
        # and rejects K/V-gather compositions via that invariant.
        for cfg, overrides, pattern in (
            (
                Magi2PipelineConfig(),
                {"num_gpus": 4, "ulysses_degree": 2, "kv_gather_degree": 2},
                "must equal --sp-degree",
            ),
            (
                Magi2PipelineConfig(),
                {"num_gpus": 2, "kv_gather_degree": 2},
                "must equal --sp-degree",
            ),
            (
                Magi2BasePipelineConfig(),
                {"num_gpus": 4, "ulysses_degree": 2, "kv_gather_degree": 2},
                r"tp_size \* ulysses_degree \* ring_degree == num_gpus",
            ),
            (
                Magi2BasePipelineConfig(),
                {"num_gpus": 2, "kv_gather_degree": 2},
                r"tp_size \* ulysses_degree \* ring_degree == num_gpus",
            ),
            (
                NomasPipelineConfig(),
                {"num_gpus": 4, "ulysses_degree": 2, "kv_gather_degree": 2},
                "ulysses_degree=sp_degree",
            ),
            (
                NomasPipelineConfig(),
                {"num_gpus": 2, "kv_gather_degree": 2},
                "ulysses_degree=sp_degree",
            ),
        ):
            with self.subTest(cfg=type(cfg).__name__, overrides=overrides):
                with self.assertRaisesRegex(ValueError, pattern):
                    _from_dict_without_model_resolution(
                        {
                            "model_path": "/fake",
                            "performance_mode": "manual",
                            **overrides,
                        },
                        cfg,
                    )

    def test_gqa_kv_heads_keep_ulysses_and_reject_bad_tp_kv_divisibility(self):
        """With Ulysses GQA KV-head replication, valid TP-local GQA keeps Ulysses;
        only TP-incompatible KV head counts fall back to K/V gather."""
        # Cosmos3: 32Q / 8KV (num_key_value_heads); Krea2: 48Q / 12KV (kvheads).
        gqa_ulysses_cases = [
            # local_q = 16, local_kv = 4 (divides 4) -> Case A zero-copy Ulysses
            (Cosmos3Config(), 8, 2, 4),
            # local_q = 8 (divides 4), local_kv = 2 -> Case B replicated Ulysses
            (Cosmos3Config(), 16, 4, 4),
            # local_q = 4 (divides 4), tp >= kv_heads -> local_kv = 1 -> Case B Ulysses
            (Cosmos3Config(), 32, 8, 4),
            # local_q = 48 (divides 8), local_kv = 12 -> Case C LCM-replicated Ulysses
            (Krea2PipelineConfig(), 8, 1, 8),
        ]
        for cfg, num_gpus, tp_size, expected_sp in gqa_ulysses_cases:
            with self.subTest(cfg=type(cfg).__name__, num_gpus=num_gpus, tp=tp_size):
                args = _from_dict_without_model_resolution(
                    {
                        "model_path": "/fake",
                        "num_gpus": num_gpus,
                        "tp_size": tp_size,
                        "performance_mode": "manual",
                    },
                    cfg,
                )
                self.assertEqual(args.sp_degree, expected_sp)
                self.assertEqual(args.ulysses_degree, expected_sp)
                self.assertEqual(args.kv_gather_degree, 1)
                self.assertFalse(args.sp_split_auto)

        # TP-incompatible KV heads (6 KV heads do not divide tp_size=4) fall back to K/V gather.
        bad_tp_kv_cfg = PipelineConfig()
        bad_tp_kv_cfg.dit_config.arch_config.num_attention_heads = 12
        bad_tp_kv_cfg.dit_config.arch_config.num_kv_heads = 6
        args = _from_dict_without_model_resolution(
            {
                "model_path": "/fake",
                "num_gpus": 16,
                "tp_size": 4,
                "performance_mode": "manual",
            },
            bad_tp_kv_cfg,
        )
        self.assertEqual(args.sp_degree, 4)
        self.assertEqual(args.ulysses_degree, 1)
        self.assertEqual(args.kv_gather_degree, 4)
        self.assertTrue(args.sp_split_auto)


class TestFSDPMeshSafety(unittest.TestCase):
    def test_dp_defaults_hsdp_within_replicas(self):
        """DP > 1 scopes orthogonal HSDP dims to each DP replica's non-TP domain."""
        args = _from_dict_without_model_resolution(
            {
                "model_path": "/fake",
                "num_gpus": 4,
                "dp_size": 2,
                "performance_mode": "manual",
            }
        )

        self.assertEqual(args.hsdp_replicate_dim, 1)
        self.assertEqual(args.hsdp_shard_dim, 2)

    def test_dp_with_explicit_hsdp_replicate_dim_requires_explicit_shard_dim(self):
        """DP > 1 + explicit --hsdp-replicate-dim > 1 without --hsdp-shard-dim fails fast only when FSDP is enabled."""
        with self.assertRaisesRegex(ValueError, "hsdp-shard-dim"):
            _from_dict_without_model_resolution(
                {
                    "model_path": "/fake",
                    "num_gpus": 4,
                    "dp_size": 2,
                    "hsdp_replicate_dim": 2,
                    "use_fsdp_inference": True,
                    "performance_mode": "manual",
                }
            )

        # Disabled FSDP on the serve CLI must not reject legacy --hsdp-replicate-dim.
        from sglang.multimodal_gen.runtime.entrypoints.cli.serve import (
            add_multimodal_gen_serve_args,
        )

        disabled_args = _parse_server_args_cli(
            [
                "--model-path",
                "/fake",
                "--num-gpus",
                "4",
                "--dp-size",
                "2",
                "--sp-degree",
                "2",
                "--hsdp-replicate-dim",
                "2",
                "--performance-mode",
                "manual",
                "--use-fsdp-inference",
                "false",
            ],
            add_args=add_multimodal_gen_serve_args,
            prog=("sglang", "serve"),
        )
        self.assertFalse(disabled_args.use_fsdp_inference)
        self.assertEqual(disabled_args.dp_size, 2)
        self.assertEqual(disabled_args.sp_degree, 2)
        self.assertEqual(disabled_args.hsdp_replicate_dim, 2)

        # Passing both flags explicitly confirms intra-replica HSDP (2 x 2 inside each 4-GPU DP replica).
        args = _from_dict_without_model_resolution(
            {
                "model_path": "/fake",
                "num_gpus": 8,
                "dp_size": 2,
                "hsdp_replicate_dim": 2,
                "hsdp_shard_dim": 2,
                "use_fsdp_inference": True,
                "performance_mode": "manual",
            }
        )
        self.assertEqual(args.hsdp_replicate_dim, 2)
        self.assertEqual(args.hsdp_shard_dim, 2)

    def test_fsdp_rejects_cross_dp_or_mismatched_hsdp_mesh(self):
        """Enabled FSDP must reject HSDP meshes that cross DP replicas or mismatch domain size."""
        for overrides in (
            {"dp_size": 2, "hsdp_replicate_dim": 1, "hsdp_shard_dim": 4},
            {"dp_size": 1, "hsdp_replicate_dim": 2, "hsdp_shard_dim": 4},
        ):
            with self.subTest(**overrides):
                with self.assertRaises(ValueError):
                    _from_dict_without_model_resolution(
                        {
                            "model_path": "/fake",
                            "num_gpus": 4,
                            "use_fsdp_inference": True,
                            "performance_mode": "manual",
                            **overrides,
                        }
                    )

    def test_fsdp_with_tp_raises_when_explicit_and_disables_when_auto(self):
        """Pure TP (sp * cfg == 1) rejects explicit FSDP and disables auto-FSDP; TP x SP composes orthogonally."""
        with self.assertRaisesRegex(ValueError, "tp-size"):
            _from_dict_without_model_resolution(
                {
                    "model_path": "/fake",
                    "num_gpus": 2,
                    "tp_size": 2,
                    "use_fsdp_inference": True,
                    "performance_mode": "manual",
                }
            )

        # Orthogonal TP=2 x SP=2 has a 2-rank non-TP FSDP domain and succeeds.
        tp_sp_args = _from_dict_without_model_resolution(
            {
                "model_path": "/fake",
                "num_gpus": 4,
                "tp_size": 2,
                "use_fsdp_inference": True,
                "performance_mode": "manual",
            }
        )
        self.assertTrue(tp_sp_args.use_fsdp_inference)
        self.assertEqual(tp_sp_args.hsdp_replicate_dim, 1)
        self.assertEqual(tp_sp_args.hsdp_shard_dim, 2)

        with (
            patch.object(
                PipelineConfig,
                "from_kwargs",
                side_effect=lambda *_args, **_kwargs: ZImagePipelineConfig(),
            ),
            patch.object(ServerArgs, "_model_default_uses_cfg", return_value=True),
            mock_cuda_platform(memory_gb=80),
        ):
            tp1_args = ServerArgs.from_dict(
                {
                    "model_path": "Tongyi-MAI/Z-Image",
                    "num_gpus": 2,
                    "tp_size": 1,
                    "performance_mode": "speed",
                }
            )
            pure_tp2_args = ServerArgs.from_dict(
                {
                    "model_path": "Tongyi-MAI/Z-Image",
                    "num_gpus": 2,
                    "tp_size": 2,
                    "performance_mode": "speed",
                }
            )
        self.assertTrue(tp1_args.use_fsdp_inference)
        self.assertFalse(pure_tp2_args.use_fsdp_inference)


class TestFSDPShardConditions(unittest.TestCase):
    def test_helpers_match_only_direct_block_entries(self):
        self.assertTrue(
            is_module_list_entry("transformer_blocks.0", "transformer_blocks")
        )
        self.assertFalse(
            is_module_list_entry("transformer_blocks.0.ff.net.0", "transformer_blocks")
        )
        self.assertTrue(
            is_module_list_entry_in(
                "single_transformer_blocks.12",
                ("transformer_blocks", "single_transformer_blocks"),
            )
        )
        self.assertFalse(
            is_module_list_entry_in(
                "single_transformer_blocks.12.attn.to_out.0",
                ("transformer_blocks", "single_transformer_blocks"),
            )
        )

    def test_qwen_dit_has_fsdp_shard_condition(self):
        conditions = QwenImageTransformer2DModel._fsdp_shard_conditions

        self.assertTrue(conditions)
        self.assertTrue(conditions[0]("transformer_blocks.0", None))
        self.assertFalse(conditions[0]("transformer_blocks.0.attn", None))
        self.assertFalse(conditions[0]("transformer_blocks.0.ff.net.0", None))

    def test_zimage_condition_keeps_inner_numbered_modules(self):
        self.assertTrue(is_zimage_layer("layers.0.mlp.0", None))
        self.assertTrue(is_zimage_layer("noise_refiner.0.attention.to_out.0", None))
        self.assertFalse(is_zimage_layer("transformer_blocks.0", None))


class TestModelIdResolution(unittest.TestCase):
    def setUp(self):
        _get_config_info.cache_clear()

    def test_model_id_overrides_arbitrary_local_path(self):
        # a local path whose directory name does not match any HF repo name;
        # --model-id tells the engine which config to use
        info = _get_config_info("/data/my-custom-qwen", model_id="Qwen-Image")
        self.assertIsNotNone(info)

        self.assertIs(info.pipeline_config_cls, QwenImagePipelineConfig)

    def test_hf_cache_snapshot_path_resolves_registered_nvfp4_model(self):
        with tempfile.TemporaryDirectory() as hub:
            path = os.path.join(
                hub,
                "models--black-forest-labs--FLUX.2-dev-NVFP4",
                "snapshots",
                "142b87e70bc3006937b7093d89ff287b5f59f071",
            )
            os.makedirs(path)
            info = _get_config_info(path)
        self.assertIsNotNone(info)

    def test_sana_wm_model_path_resolves_registry(self):
        info = _get_config_info("Efficient-Large-Model/SANA-WM_bidirectional")
        self.assertIs(info.pipeline_config_cls, SanaWMPipelineConfig)

    def test_model_id_unknown_falls_back_without_crash(self):
        # unrecognized model_id: should warn and fall back to path-based detection
        # with an unresolvable path, expect RuntimeError from the detector step
        with self.assertRaises((RuntimeError, Exception)):
            _get_config_info("/data/no-such-model", model_id="NonExistentModelXYZ")


class TestPerRoleParallelism(unittest.TestCase):
    """Test per-role parallelism args and get_role_parallelism helper."""

    def _from_dict(self, kwargs):
        return _from_dict_without_model_resolution(kwargs)

    def test_stage_role_rebuilds_defaults_and_isolates_model_config(self):
        def config(kwargs):
            if "pipeline_config" in kwargs:
                return kwargs["pipeline_config"]
            return (
                ZImagePipelineConfig()
                if kwargs["model_path"] == "/image"
                else WanT2V480PConfig()
            )

        with (
            patch.object(PipelineConfig, "from_kwargs", side_effect=config),
            patch.object(ServerArgs, "_model_default_uses_cfg", return_value=True),
            mock_cuda_platform(),
        ):
            source = ServerArgs.from_kwargs(
                model_path="/video",
                stage_deployment="pools.json",
                num_gpus=2,
                attention_backend="TORCH_SDPA",
                disagg_timeout=17,
            )
            worker = source.for_stage_role("text", num_gpus=1)
            self.assertEqual(worker.num_gpus, 1)
            self.assertEqual(
                worker.tp_size * worker.sp_degree * worker.cfg_parallel_degree, 1
            )
            self.assertEqual(worker.attention_backend, "TORCH_SDPA")
            self.assertIsNot(worker.pipeline_config, source.pipeline_config)
            image = source.for_stage_role("image", model_path="/image", num_gpus=1)
            self.assertIsInstance(image.pipeline_config, ZImagePipelineConfig)
            self.assertIsInstance(source.pipeline_config, WanT2V480PConfig)
            self.assertFalse(image.is_arg_explicitly_set("attention_backend"))
            self.assertEqual(image.disagg_timeout, 17)
            self.assertEqual(image.stage_deployment, "pools.json")
            overridden = source.for_stage_role(
                "image", model_path="/image", pipeline_config=image.pipeline_config
            )
            self.assertIsNot(overridden.pipeline_config, image.pipeline_config)
            self.assertEqual(source.num_gpus, 2)
            self.assertIsNone(source.stage_role)

    def test_role_derivation_recalculates_automatic_topology(self):
        with (
            patch.object(
                PipelineConfig, "from_kwargs", side_effect=lambda _: WanT2V480PConfig()
            ),
            patch.object(ServerArgs, "_model_default_uses_cfg", return_value=True),
            mock_cuda_platform(),
        ):
            for source_options in ({}, {"enable_cfg_parallel": False}):
                source = ServerArgs.from_kwargs(
                    model_path="/fake", num_gpus=2, **source_options
                )
                original = vars(source).copy()
                explicit = source._explicit_arg_names.copy()
                for role in (
                    RoleType.ENCODER,
                    RoleType.PROMPT_ENCODER,
                    RoleType.IMAGE_ENCODER,
                    RoleType.DENOISER,
                    RoleType.DECODER,
                ):
                    for devices in (1, 2, 4):
                        with self.subTest(
                            options=source_options, role=role, gpus=devices
                        ):
                            args = source.for_disagg_role(role, num_gpus=devices)
                            self.assertEqual(args.hsdp_shard_dim, devices)
                            self.assertEqual(
                                args.tp_size
                                * args.sp_degree
                                * args.cfg_parallel_degree,
                                devices,
                            )
                            self.assertEqual(args.disagg_role, role)
                            self.assertTrue(args.disagg_mode)
                            if devices == 1:
                                self.assertFalse(args.enable_cfg_parallel)
                                self.assertEqual(args.kv_gather_degree, 1)
                                self.assertFalse(args.sp_split_auto)
                self.assertEqual(vars(source), original)
                self.assertEqual(source._explicit_arg_names, explicit)

    def test_role_derivation_respects_explicit_parallelism(self):
        with (
            patch.object(
                PipelineConfig, "from_kwargs", side_effect=lambda _: WanT2V480PConfig()
            ),
            patch.object(ServerArgs, "_model_default_uses_cfg", return_value=True),
            mock_cuda_platform(),
        ):
            for role, option, field in (
                (RoleType.ENCODER, "encoder_tp", "tp_size"),
                (RoleType.DENOISER, "denoiser_tp", "tp_size"),
                (RoleType.DENOISER, "denoiser_sp", "sp_degree"),
                (RoleType.DENOISER, "denoiser_ulysses", "ulysses_degree"),
                (RoleType.DECODER, "decoder_sp", "sp_degree"),
            ):
                with self.subTest(role=role, option=option):
                    source = ServerArgs.from_kwargs(
                        model_path="/fake", num_gpus=2, **{option: 2}
                    )
                    args = source.for_disagg_role(role)
                    self.assertEqual(vars(args)[field], 2)
                    self.assertEqual(args.cfg_parallel_degree, 1)
                    self.assertTrue(args.is_arg_explicitly_set(field))
                    self.assertFalse(source.is_arg_explicitly_set(field))

            source = ServerArgs.from_kwargs(model_path="/fake", num_gpus=2, tp_size=2)
            self.assertEqual(source.for_disagg_role(RoleType.DENOISER).tp_size, 2)
            source.denoiser_tp = 1
            self.assertEqual(source.for_disagg_role(RoleType.DENOISER).tp_size, 1)

            for options in (
                {"tp_size": 2},
                {"cfg_parallel_degree": 2},
                {"enable_cfg_parallel": True},
                {"hsdp_shard_dim": 2},
                {"kv_gather_degree": 2, "enable_cfg_parallel": False},
                {"denoiser_tp": 2, "cfg_parallel_degree": 2},
            ):
                with self.subTest(invalid=options):
                    source = ServerArgs.from_kwargs(
                        model_path="/fake", num_gpus=2, **options
                    )
                    with self.assertRaises(ValueError):
                        source.for_disagg_role(RoleType.DENOISER, num_gpus=1)

    def test_defaults_are_none(self):
        args = self._from_dict({"model_path": "/fake"})
        from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType

        for role in [RoleType.ENCODER, RoleType.DENOISER, RoleType.DECODER]:
            par = args.get_role_parallelism(role)
            self.assertIsNone(par["tp_size"])
            self.assertIsNone(par["sp_degree"])
            self.assertIsNone(par["ulysses_degree"])
            self.assertIsNone(par["ring_degree"])

    def test_encoder_overrides(self):
        args = self._from_dict({"model_path": "/fake", "encoder_tp": 2})
        from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType

        par = args.get_role_parallelism(RoleType.ENCODER)
        self.assertEqual(par["tp_size"], 2)
        self.assertIsNone(par["sp_degree"])
        self.assertIsNone(par["ulysses_degree"])
        self.assertIsNone(par["ring_degree"])

    def test_denoiser_overrides(self):
        args = self._from_dict(
            {
                "model_path": "/fake",
                "denoiser_tp": 1,
                "denoiser_sp": 8,
                "denoiser_ulysses": 4,
                "denoiser_ring": 2,
            }
        )
        from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType

        par = args.get_role_parallelism(RoleType.DENOISER)
        self.assertEqual(par["tp_size"], 1)
        self.assertEqual(par["sp_degree"], 8)
        self.assertEqual(par["ulysses_degree"], 4)
        self.assertEqual(par["ring_degree"], 2)

    def test_decoder_overrides(self):
        args = self._from_dict({"model_path": "/fake", "decoder_sp": 2})
        from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType

        par = args.get_role_parallelism(RoleType.DECODER)
        self.assertIsNone(par["tp_size"])
        self.assertEqual(par["sp_degree"], 2)
        self.assertIsNone(par["ulysses_degree"])
        self.assertIsNone(par["ring_degree"])

    def test_removed_decoder_tp_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "decoder_tp.*decoder_sp"):
            self._from_dict({"model_path": "/fake", "decoder_tp": 2})

    def test_monolithic_returns_all_none(self):
        args = self._from_dict({"model_path": "/fake", "encoder_tp": 2})
        from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType

        par = args.get_role_parallelism(RoleType.MONOLITHIC)
        self.assertIsNone(par["tp_size"])
        self.assertIsNone(par["sp_degree"])

    def test_mixed_roles_independent(self):
        """Per-role args don't interfere with each other."""
        args = self._from_dict(
            {
                "model_path": "/fake",
                "encoder_tp": 1,
                "denoiser_tp": 2,
                "decoder_sp": 4,
            }
        )
        from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType

        self.assertEqual(args.get_role_parallelism(RoleType.ENCODER)["tp_size"], 1)
        self.assertEqual(args.get_role_parallelism(RoleType.DENOISER)["tp_size"], 2)
        self.assertEqual(args.get_role_parallelism(RoleType.DECODER)["sp_degree"], 4)

    def test_gpu_ids_normalize_lists_and_commas(self):
        args = self._from_dict({"model_path": "/fake", "gpu_ids": ["0,1", "6", "7 8"]})

        self.assertEqual(args.gpu_ids, [0, 1, 6, 7, 8])

    def test_gpu_ids_reject_duplicates(self):
        with self.assertRaisesRegex(ValueError, "duplicate GPU ids"):
            self._from_dict({"model_path": "/fake", "gpu_ids": ["0,1", "1"]})

    def test_pool_endpoints_use_role_and_scheduler_ports(self):
        args = self._from_dict(
            {
                "model_path": "/fake",
                "disagg_role": "denoiser",
                "disagg_server_addr": "tcp://127.0.0.1:30000",
                "scheduler_port": 5600,
                "host": "0.0.0.0",
                "disagg_p2p_hostname": "10.0.0.7",
            }
        )

        self.assertEqual(args.derive_pool_result_endpoint(), "tcp://127.0.0.1:30002")
        self.assertEqual(
            args.derive_pool_work_endpoint(),
            f"tcp://10.0.0.7:{args.scheduler_port}",
        )

    def test_pool_worker_defaults_to_loopback_independently_of_http_host(self):
        args = self._from_dict({"model_path": "/fake", "host": "0.0.0.0"})
        self.assertEqual(
            args.derive_pool_work_endpoint(), f"tcp://127.0.0.1:{args.scheduler_port}"
        )
        args.disagg_p2p_hostname = "::1"
        self.assertEqual(
            args.derive_pool_work_endpoint(), f"tcp://[::1]:{args.scheduler_port}"
        )

    def test_pool_result_endpoint_validates_addr_and_role(self):
        args = self._from_dict({"model_path": "/fake", "disagg_server_addr": "bad"})
        with self.assertRaisesRegex(ValueError, "disagg_server_addr must be"):
            args.derive_pool_result_endpoint()

        args = self._from_dict(
            {"model_path": "/fake", "disagg_server_addr": "127.0.0.1:30000"}
        )
        with self.assertRaisesRegex(ValueError, "only defined for worker roles"):
            args.derive_pool_result_endpoint()


class TestPipelineResolutionCliOverride(unittest.TestCase):
    def setUp(self):
        _get_config_info.cache_clear()
        model_index = patch(
            "sglang.multimodal_gen.registry.maybe_download_model_index",
            return_value={"_class_name": "QwenImageLayeredPipeline"},
        )
        model_index.start()
        self.addCleanup(model_index.stop)
        self.addCleanup(_get_config_info.cache_clear)

    def test_resolution_flag_overrides_qwen_image_layered_pipeline_config(self):
        server_args = _parse_server_args_cli(
            ["--model-path", "Qwen/Qwen-Image-Layered", "--resolution", "768"],
            patch_pipeline_config=False,
        )

        self.assertEqual(server_args.pipeline_config.resolution, 768)

    def test_disable_autocast_is_preserved_after_pipeline_config_resolution(self):
        server_args = _parse_server_args_cli(
            ["--model-path", "Qwen/Qwen-Image-Layered", "--disable-autocast", "true"],
            patch_pipeline_config=False,
        )

        self.assertTrue(server_args.pipeline_config.disable_autocast)
        self.assertTrue(server_args.disable_autocast)

    def test_enable_torch_compile_reaches_server_args_for_joy_image_edit(self):
        """A pipeline config attribute named like a server flag takes the value
        and removes it from the server args, so the flag does nothing."""
        server_args = _parse_server_args_cli(
            [
                "--model-path",
                "jdopensource/JoyAI-Image-Edit-Diffusers",
                "--enable-torch-compile",
                "true",
            ],
            patch_pipeline_config=False,
        )

        self.assertIsInstance(server_args.pipeline_config, JoyImageEditPipelineConfig)
        self.assertTrue(server_args.enable_torch_compile)


class TestDisaggTimeoutArgs(unittest.TestCase):
    def test_disagg_role_alias_cli_arg_is_accepted(self):
        parser = _make_cli_parser()
        args, _unknown = parser.parse_known_args(
            ["--model-path", "/fake", "--disagg-role", "denoising"]
        )

        self.assertEqual(args.disagg_role, "denoising")

    def test_disagg_role_alias_normalizes_to_denoiser(self):
        from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType

        args = _from_dict_without_model_resolution(
            {"model_path": "/fake", "disagg_role": "denoising"}
        )

        self.assertEqual(args.disagg_role, RoleType.DENOISER)


class TestSchedulerRpcTimeoutArgs(unittest.TestCase):
    def test_scheduler_rpc_timeout_rejects_invalid_values(self):
        invalid_values = (0, -1, MAX_SCHEDULER_RPC_TIMEOUT_S + 1, True, 1.5, "1")

        for invalid_value in invalid_values:
            with self.subTest(invalid_value=invalid_value):
                with self.assertRaisesRegex(
                    ValueError, "scheduler_rpc_timeout must be None"
                ):
                    _from_dict_without_model_resolution(
                        {
                            "model_path": "/fake",
                            "scheduler_rpc_timeout": invalid_value,
                        }
                    )


class TestHttpGracefulShutdownTimeoutArgs(unittest.TestCase):
    def test_config_values(self):
        for timeout in (None, 0, 30):
            with self.subTest(timeout=timeout):
                args = _from_dict_without_model_resolution(
                    {"model_path": "/fake", "http_graceful_shutdown_timeout": timeout}
                )
                self.assertEqual(args.http_graceful_shutdown_timeout, timeout)
        for timeout in (-1, True, 1.5, "1"):
            with self.subTest(timeout=timeout):
                with self.assertRaisesRegex(
                    ValueError, "http_graceful_shutdown_timeout"
                ):
                    _from_dict_without_model_resolution(
                        {
                            "model_path": "/fake",
                            "http_graceful_shutdown_timeout": timeout,
                        }
                    )


class TestNcclNvlsArgs(unittest.TestCase):
    def test_enable_nccl_nvls_cli_arg(self):
        parser = _make_cli_parser()

        default_args, _ = parser.parse_known_args(["--model-path", "/fake"])
        enabled_args, _ = parser.parse_known_args(
            ["--model-path", "/fake", "--enable-nccl-nvls"]
        )
        disabled_args, _ = parser.parse_known_args(
            ["--model-path", "/fake", "--enable-nccl-nvls", "false"]
        )

        self.assertFalse(default_args.enable_nccl_nvls)
        self.assertTrue(enabled_args.enable_nccl_nvls)
        self.assertFalse(disabled_args.enable_nccl_nvls)


class TestAutoResidencyOverlay(_CudaPlatformTestCase):
    def _args(self) -> ServerArgs:
        return _from_dict_without_model_resolution(
            {"model_path": "test/model", "vae_cpu_offload": True}
        )

    def test_overlay_overrides_and_clears_without_touching_configured_mode(self):
        args = self._args()
        self.assertEqual(args.residency_mode("vae"), COMPONENT_OFFLOAD)

        args.set_auto_residency_mode("vae", RESIDENT)
        self.assertEqual(args.residency_mode("vae"), RESIDENT)
        self.assertEqual(args.configured_residency_mode("vae"), COMPONENT_OFFLOAD)

        args.set_auto_residency_mode("vae", SNAPSHOT_OFFLOAD)
        self.assertEqual(args.residency_mode("vae"), SNAPSHOT_OFFLOAD)
        self.assertEqual(args.configured_residency_mode("vae"), COMPONENT_OFFLOAD)

        args.clear_auto_residency_mode("vae")
        self.assertEqual(args.residency_mode("vae"), COMPONENT_OFFLOAD)
        with self.assertRaises(ValueError):
            args.set_auto_residency_mode("vae", "invalid-mode")

    def test_loader_requirement_outranks_overlay_and_keeps_first_owner(self):
        args = self._args()
        args.set_auto_residency_mode("transformer", LAYERWISE_OFFLOAD)
        args.require_component_resident("transformer", feature_name="fp8")
        args.require_component_resident("transformer", feature_name="lora")

        self.assertEqual(args.residency_mode("transformer"), RESIDENT)
        self.assertEqual(args.component_residency_requirement("transformer"), "fp8")
        with self.assertRaisesRegex(ValueError, "fp8 requires it resident"):
            args.set_auto_residency_mode("transformer", COMPONENT_OFFLOAD)


class TestDirectGpuWeightLoading(_CudaPlatformTestCase):
    def _args(self) -> ServerArgs:
        args = ServerArgs.__new__(ServerArgs)
        args.direct_gpu_weight_loading = True
        args.component_direct_gpu_weight_loading = {}
        args.component_residency = None
        args.cpu_offload_components = None
        args.dit_cpu_offload = False
        args.dit_layerwise_offload = False
        args.layerwise_offload_components = []
        args.text_encoder_cpu_offload = False
        args.image_encoder_cpu_offload = False
        args.vae_cpu_offload = False
        args.use_fsdp_inference = False
        args.tp_size = 1
        args._explicit_arg_names = set()
        args._required_resident_components = {}
        args._component_layerwise_capabilities = {}
        return args

    def test_cli_defaults_off_and_parses_explicit_enable(self):
        parser = _make_cli_parser()

        default_args, _ = parser.parse_known_args(["--model-path", "/fake"])
        enabled_args, _ = parser.parse_known_args(
            ["--model-path", "/fake", "--direct-gpu-weight-loading"]
        )

        self.assertFalse(default_args.direct_gpu_weight_loading)
        self.assertTrue(enabled_args.direct_gpu_weight_loading)

    def test_component_direct_gpu_parser_is_exact_and_boolean(self):
        values, remaining = ServerArgs._extract_component_direct_gpu_weight_loading(
            [
                "--component-direct-gpu-weight-loading.video-vae",
                "--component-direct-gpu-weight-loading.audio_vae=false",
                "--other-flag",
            ]
        )

        self.assertEqual({"video_vae": True, "audio_vae": False}, values)
        self.assertEqual(["--other-flag"], remaining)

    def test_component_direct_gpu_rejects_nonresident_component(self):
        args = self._args()
        args.direct_gpu_weight_loading = False
        args.component_direct_gpu_weight_loading = {"video_vae": True}
        args.vae_cpu_offload = True

        with patch.object(current_platform, "is_cuda", return_value=True):
            with self.assertRaisesRegex(ValueError, "'video_vae' to be resident"):
                args._validate_direct_gpu_weight_loading()

    def test_rejects_cpu_offload_fsdp_and_tp(self):
        cpu_offload_args = self._args()
        cpu_offload_args.dit_cpu_offload = True
        fsdp_args = self._args()
        fsdp_args.use_fsdp_inference = True
        tp_args = self._args()
        tp_args.tp_size = 2

        with patch.object(current_platform, "is_cuda", return_value=True):
            with self.assertRaisesRegex(ValueError, "GPU-resident DiT"):
                cpu_offload_args._validate_direct_gpu_weight_loading()
            with self.assertRaisesRegex(ValueError, "FSDP"):
                fsdp_args._validate_direct_gpu_weight_loading()
            with self.assertRaisesRegex(ValueError, "tp-size 1"):
                tp_args._validate_direct_gpu_weight_loading()


class TestLayerwiseResidencyLifetime(unittest.TestCase):
    def _help_by_option(self):
        parser = _make_cli_parser()
        return {
            action.option_strings[0]: (action.help or "")
            for action in parser._actions
            if action.option_strings
        }

    def test_cli_accepts_the_two_lifetimes_and_rejects_others(self):
        parser = _make_cli_parser()
        args = parser.parse_args(
            ["--model-path", "/fake", "--dit-layerwise-residency-lifetime", "permanent"]
        )
        self.assertEqual(args.dit_layerwise_residency_lifetime, "permanent")
        self.assertEqual(
            parser.parse_args(
                ["--model-path", "/fake"]
            ).dit_layerwise_residency_lifetime,
            "stage",
        )
        with self.assertRaises(SystemExit):
            parser.parse_args(
                [
                    "--model-path",
                    "/fake",
                    "--dit-layerwise-residency-lifetime",
                    "sometimes",
                ]
            )

    def test_forward_is_accepted_as_the_old_name_of_stage(self):
        parser = _make_cli_parser()
        parser.parse_args(
            ["--model-path", "/fake", "--dit-layerwise-residency-lifetime", "forward"]
        )
        self.assertEqual(
            _from_dict_without_model_resolution(
                {
                    "model_path": "/data/my-model",
                    "dit_layerwise_residency_lifetime": "forward",
                }
            ).dit_layerwise_residency_lifetime,
            "stage",
        )

    def test_python_api_rejects_an_unknown_lifetime(self):
        # argparse choices cover the CLI only; ServerArgs is also built directly.
        with self.assertRaisesRegex(ValueError, "dit-layerwise-residency-lifetime"):
            _from_dict_without_model_resolution(
                {
                    "model_path": "/data/my-model",
                    "dit_layerwise_residency_lifetime": "sometimes",
                }
            )

    def test_help_says_when_layers_are_placed_and_released(self):
        """A user reads these to decide between the two; both answers must be there."""
        help_by_option = self._help_by_option()
        dit_help = help_by_option["--dit-layerwise-residency-lifetime"]
        for claim in (
            "'stage' (default)",
            "'permanent'",
            "load time",
            "never released",
        ):
            self.assertIn(claim, dit_help)
        per_component_help = help_by_option["--layerwise-residency-lifetime"]
        for claim in ("transformer=permanent", "never releases"):
            self.assertIn(claim, per_component_help)
        # The resident-layer flags point at the lifetime knob instead of
        # describing a lifetime of their own.
        self.assertIn(
            "--dit-layerwise-residency-lifetime",
            help_by_option["--dit-layerwise-resident-layers"],
        )
        self.assertIn(
            "--layerwise-residency-lifetime",
            help_by_option["--layerwise-resident-layers"],
        )


if __name__ == "__main__":
    unittest.main()


def test_resident_layer_help_describes_the_actual_scope():
    """The two resident-layer flags used to promise something they do not do.

    `--dit-layerwise-resident-layers` said the layers were "permanently resident
    on GPU" and `--layerwise-resident-layers` said they were "transferred once at
    startup", with an auxiliary component that runs once per request still
    benefiting. The resident set is released when a use ends, so a component
    whose use is one forward pass re-transfers all of it every request --
    measured on Qwen-Image-2.1, `text_encoder=0.8` reports `resident=53/66` and
    changes neither memory nor latency.

    Pinned here because a help string is exactly the kind of claim that drifts
    back when someone edits nearby.
    """
    parser = _make_cli_parser()
    help_by_option = {
        action.option_strings[0]: (action.help or "")
        for action in parser._actions
        if action.option_strings
    }

    dit_help = help_by_option["--dit-layerwise-resident-layers"]
    assert "permanently resident" not in dit_help
    assert "once per request" in dit_help
    assert "life of the server" in dit_help

    per_component_help = help_by_option["--layerwise-resident-layers"]
    assert "once at startup" not in per_component_help
    assert "still benefits" not in per_component_help
    assert "once per request" in per_component_help
    assert "has no effect" in per_component_help
