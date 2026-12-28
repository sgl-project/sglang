import argparse
import json
import os
import pickle
import shutil
import signal
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import msgspec
import msgspec.structs
import torch

import sglang.srt.server_args as server_args_module
from sglang.srt.arg_groups import (
    kv_cache_hook,
    parallel_hook,
    pd_disaggregation_hook,
    serving_hook,
    validation_hook,
)
from sglang.srt.arg_groups.attention_hook import (
    handle_attention_backend_compatibility,
    handle_deterministic_inference,
)
from sglang.srt.arg_groups.auto_kv_sizing import AutoKVSizingDecision
from sglang.srt.arg_groups.choices import (
    KV_CACHE_DTYPE_CHOICES,
    WATERMARK_ALGORITHM_CHOICES,
)
from sglang.srt.arg_groups.cuda_graph_hook import (
    apply_cuda_graph_compatibility,
    finalize_cuda_graph_prefill_max_context,
    handle_cuda_graph_config,
)
from sglang.srt.arg_groups.field_order import POSITIONAL_FIELD_ORDER
from sglang.srt.arg_groups.hicache_hook import (
    handle_hicache,
    handle_hicache_ratio_default,
)
from sglang.srt.arg_groups.hisparse_hook import (
    _hisparse_allowed_backends,
    _hisparse_default_backend,
    validate_hisparse,
    validate_hisparse_dsa_backend,
    validate_hisparse_kv_cache_dtype,
)
from sglang.srt.arg_groups.kv_cache_hook import (
    handle_cache_compatibility,
    handle_int8_kv_cache_compatibility,
    handle_kv4_compatibility,
    handle_mxfp8_kv_cache_compatibility,
    handle_nvfp4_prefill_kv_dequant_dtype,
    handle_platform_kv_cache_dtype_compatibility,
    validate_prefill_only_disable_kv_cache_args,
)
from sglang.srt.arg_groups.kv_shard_hook import (
    handle_kv_cache_sharding,
    kv_shard_storage_backend_supported,
    register_kv_shard_storage_backend,
    validate_kv_shard_attention_backend,
)
from sglang.srt.arg_groups.lora_hook import check_lora_server_args
from sglang.srt.arg_groups.mamba_hook import (
    handle_int8_mamba_checkpoint,
    handle_mamba_backend,
)
from sglang.srt.arg_groups.memory_hook import (
    adjust_mem_fraction_for_vlm,
    finalize_prefill_token_budget,
    handle_gpu_memory_settings,
)
from sglang.srt.arg_groups.model_path_hook import handle_load_format
from sglang.srt.arg_groups.moe_hook import (
    handle_a2a_moe,
    handle_moe_kernel_config,
    resolve_ascend_ops_speculative_draft,
    validate_deepep_v2_dispatch_token_budget,
    validate_deepep_v2_speculative_draft,
)
from sglang.srt.arg_groups.overrides import (
    declare_resolution,
    max_speculative_num_draft_tokens,
    resolution_result,
)
from sglang.srt.arg_groups.parallel_hook import (
    handle_context_parallelism,
    handle_data_parallelism,
    handle_eplb_and_dispatch,
)
from sglang.srt.arg_groups.pd_disaggregation_hook import handle_pd_disaggregation
from sglang.srt.arg_groups.serving_hook import (
    handle_admin_api_key_env,
    handle_crash_dump_env,
    handle_grpc_args,
    handle_load_balance_method,
    handle_missing_default_values,
    handle_multimodal_feature_transport,
    handle_other_validations,
    handle_ssl_validation,
    handle_tokenizer_batching,
    ssl_verify_of,
)
from sglang.srt.arg_groups.speculative_hook import handle_speculative_decoding
from sglang.srt.arg_groups.validation_hook import (
    check_pipeline_parallel_compat,
    check_two_batch_overlap,
    validate_device_lora_backend,
)
from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.entrypoints.sidecar import (
    SGLANG_GRPC_ENDPOINT_ENV,
    _run_sidecar,
    build_sidecar_endpoint,
    rust_server_sidecar,
    start_sidecar,
)
from sglang.srt.environ import REMOVED_ENVS, envs
from sglang.srt.layers.cp.base import is_cp_enabled, is_interleave
from sglang.srt.layers.moe.utils import (
    FlashinferA2ADispatchType,
    get_flashinfer_a2a_dispatch_type,
)
from sglang.srt.lora.backend.lora_registry import LORA_SUPPORTED_BACKENDS
from sglang.srt.mem_cache import platform_kv_cache_dtype
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    Phase,
    PhaseConfig,
)
from sglang.srt.runtime_context import (
    describe_kv_events_publisher,
    get_context,
    override_platform,
)
from sglang.srt.server_args import PortArgs, ServerArgs, prepare_server_args
from sglang.srt.utils.server_args_config_parser import ConfigArgumentMerger
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    DEFAULT_SMALL_MODEL_NAME_FOR_TEST_QWEN,
    CustomTestCase,
)

register_cpu_ci(est_time=7, suite="base-a-test-cpu")
register_cpu_ci(est_time=11, suite="extra-test-cpu-intel")

# Mock get_device() so all tests run on CPU-only CI runners
_mock_device = patch(
    "sglang.srt.arg_groups.serving_hook.get_device", return_value="cuda"
)
_mock_device.start()


class TestServerArgsPositionalOrder(CustomTestCase):
    def test_new_parallel_flag_preserves_existing_positional_slots(self):
        """New options must not reinterpret existing positional constructor calls."""
        fields = msgspec.structs.fields(ServerArgs)
        for index, name in (
            (94, "disable_attn_tp_gather"),
            (95, "enable_p2p_check"),
            (96, "device"),
            (524, "grpc_response_timeout_secs"),
            (525, "enable_paged_experts"),
            (526, "paged_experts_num_resident"),
            (527, "enable_megakernel"),
            (528, "enable_megamoe_for_layernorm_sp"),
        ):
            with self.subTest(index=index):
                self.assertEqual(fields[index].name, name)
        defaults = ServerArgs(model_path="dummy")
        positional = [getattr(defaults, field.name) for field in fields[:525]]
        positional[94] = True
        positional[95] = False
        positional[96] = "cpu"
        positional[524] = 123.0

        args = ServerArgs(*positional)

        self.assertTrue(args.disable_attn_tp_gather)
        self.assertFalse(args.enable_p2p_check)
        self.assertEqual(args.device, "cpu")
        self.assertEqual(args.grpc_response_timeout_secs, 123.0)
        self.assertFalse(args.enable_megamoe_for_layernorm_sp)

    def test_builtin_fields_have_explicit_positional_slots(self):
        """New namespace fields cannot shift previously appended built-in options."""
        self.assertEqual(
            tuple(field.name for field in msgspec.structs.fields(ServerArgs)),
            POSITIONAL_FIELD_ORDER,
        )


class TestMuseSparkLaunchDefaults(CustomTestCase):
    """Minimal recipes must resolve before generic memory/backend defaults."""

    def resolve(
        self,
        *,
        platform="blackwell",
        checkpoint="modelopt_fp4",
        arch="MuseSparkForConditionalGeneration",
        draft_arch="DFlash2DraftModel",
        env_out=None,
        **options,
    ):
        from sglang.srt.arg_groups.model_override_base import resolving_view
        from sglang.srt.arg_groups.muse_spark_hook import apply_muse_spark_env_defaults

        inputs = dict(
            model_path="dummy",
            tp_size=4,
            ep_size=4,
            enable_layernorm_sp=True,
            enable_megamoe_for_layernorm_sp=None,
            device="cuda",
        )
        inputs.update(options)
        args = ServerArgs(**inputs)
        args.model_path = "/local/checkpoint"
        args._quantization_explicitly_unset = checkpoint == "unquant"
        hf = SimpleNamespace(architectures=[arch])
        args._model_config = SimpleNamespace(hf_config=hf, quantization=checkpoint)
        draft = SimpleNamespace(
            architectures=[draft_arch], dflash_config={"block_size": 16}
        )
        with (
            patch.dict(os.environ),
            override_platform(
                is_cuda=platform != "amd",
                is_hip=platform == "amd",
                is_sm100=platform == "blackwell",
                is_sm90=platform == "hopper",
                is_blackwell=platform == "blackwell",
            ),
            patch(
                "sglang.srt.arg_groups.muse_spark_hook.get_config",
                side_effect=lambda path, **kw: draft if path == "/local/draft" else hf,
            ),
        ):
            apply_muse_spark_env_defaults(args)
            if env_out is not None:
                env_out.update(os.environ)
        return resolving_view(args)

    def test_nvfp4_hardware_defaults_and_explicit_overrides(self):
        for platform, runner, fraction in (
            ("blackwell", "flashinfer_trtllm", 0.8),
            ("hopper", "marlin", 0.85),
        ):
            with self.subTest(platform=platform):
                cfg = self.resolve(platform=platform)
                self.assertEqual(
                    (cfg.quantization, cfg.moe_runner_backend, cfg.mem_fraction_static),
                    ("modelopt_fp4", runner, fraction),
                )
                explicit = self.resolve(
                    platform=platform,
                    quantization="quark_mxfp4",
                    moe_runner_backend="triton",
                    mem_fraction_static=0.72,
                    enable_megamoe_for_layernorm_sp=False,
                )
                self.assertEqual(
                    (
                        explicit.quantization,
                        explicit.moe_runner_backend,
                        explicit.mem_fraction_static,
                        explicit.enable_megamoe_for_layernorm_sp,
                    ),
                    ("quark_mxfp4", "triton", 0.72, False),
                )

    def test_megamoe_conditions_and_opt_out(self):
        self.assertTrue(self.resolve().enable_megamoe_for_layernorm_sp)
        self.assertTrue(
            self.resolve(disaggregation_mode="prefill").enable_megamoe_for_layernorm_sp
        )
        for options in (
            {"disaggregation_mode": "decode"},
            {"enable_layernorm_sp": False},
            {"ep_size": 1},
            {"ep_size": 2},
            {"platform": "hopper"},
            {"checkpoint": None},
            {"checkpoint": "unquant"},
            {"enable_megamoe_for_layernorm_sp": False},
        ):
            with self.subTest(options=options):
                self.assertFalse(
                    self.resolve(**options).enable_megamoe_for_layernorm_sp
                )

    def test_other_models_and_amd_keep_existing_defaults(self):
        for options in (
            {"platform": "amd", "checkpoint": "quark_mxfp4"},
            {"arch": "LlamaForCausalLM"},
        ):
            with self.subTest(options=options):
                cfg = self.resolve(**options)
                self.assertIsNone(cfg.quantization)
                self.assertEqual(cfg.moe_runner_backend, "auto")
                self.assertIsNone(cfg.mem_fraction_static)
                self.assertFalse(cfg.enable_megamoe_for_layernorm_sp)

    def test_dflash2_config_defaults_preserve_explicit_choices(self):
        inputs = dict(
            speculative_algorithm="DFLASH", speculative_draft_model_path="/local/draft"
        )
        for platform in ("blackwell", "hopper"):
            with self.subTest(platform=platform):
                cfg = self.resolve(platform=platform, **inputs)
                self.assertEqual(
                    (
                        cfg.speculative_draft_attention_backend,
                        cfg.speculative_num_draft_tokens,
                    ),
                    ("fa4", 8),
                )
        cfg = self.resolve(
            **inputs,
            speculative_draft_attention_backend="triton",
            speculative_num_draft_tokens=4,
        )
        self.assertEqual(
            (cfg.speculative_draft_attention_backend, cfg.speculative_num_draft_tokens),
            ("triton", 4),
        )
        cfg = self.resolve(**inputs, speculative_dflash_block_size=4)
        self.assertIsNone(cfg.speculative_num_draft_tokens)
        for options in ({"draft_arch": "DFlashDraftModel"}, {"platform": "amd"}):
            with self.subTest(options=options):
                self.assertIsNone(
                    self.resolve(
                        **inputs, **options
                    ).speculative_draft_attention_backend
                )

    def test_hopper_env_defaults_follow_the_kill_switch(self):
        """The Hopper path's environment defaults apply only to Muse Spark on SM90
        with its Hopper kernels on."""
        for options, kernels, expected in (
            ({"platform": "hopper"}, True, True),
            ({"platform": "hopper"}, False, False),
            ({"platform": "blackwell"}, True, False),
            ({"platform": "hopper", "arch": "LlamaForCausalLM"}, True, False),
        ):
            env = {}
            with (
                self.subTest(options=options, kernels=kernels),
                patch.dict(os.environ),
                envs.SGLANG_MUSE_SPARK_HOPPER_KERNELS.override(kernels),
            ):
                os.environ.pop("SGLANG_OPT_CUDA_GRAPH_FILL_FAST_PATH", None)
                self.resolve(env_out=env, **options)
                self.assertEqual(
                    "SGLANG_OPT_CUDA_GRAPH_FILL_FAST_PATH" in env, expected
                )

    def test_deterministic_inference_keeps_the_stock_hopper_path(self):
        """The Hopper kernels choose kernels and KV splits by batch shape, so
        deterministic inference (also implied by an RL on-policy target) turns
        the whole Hopper path off."""
        for options in (
            {"enable_deterministic_inference": True},
            {"rl_on_policy_target": "fsdp"},
        ):
            env = {}
            with self.subTest(options=options):
                self.resolve(platform="hopper", env_out=env, **options)
                self.assertEqual(env["SGLANG_MUSE_SPARK_HOPPER_KERNELS"], "False")

    @staticmethod
    def _write_nvfp4_checkpoint(target, standalone_quant_config=False):
        from sglang.srt.configs.muse_spark import MuseSparkConfig

        quant = {"quant_method": "modelopt", "quant_algo": "NVFP4", "group_size": 16}
        config = MuseSparkConfig(architectures=["MuseSparkForConditionalGeneration"])
        if not standalone_quant_config:
            config.quantization_config = quant
        config.save_pretrained(target)
        if standalone_quant_config:
            (target / "hf_quant_config.json").write_text(
                json.dumps({"quantization": quant})
            )

    def test_minimal_local_recipe_resolves_through_the_full_pipeline(self):
        """Omitted flags must reach later validators for both ModelOpt formats."""
        for platform in ("blackwell", "hopper"):
            for standalone_quant_config in (False, True):
                with (
                    self.subTest(platform=platform, standalone=standalone_quant_config),
                    tempfile.TemporaryDirectory() as folder,
                    patch.dict(os.environ),
                ):
                    # The hook only defaults these when unset, and any of them set by
                    # the caller's shell would turn post-capture sizing off.
                    os.environ.pop("SGLANG_ENABLE_POST_CAPTURE_KV_SIZING", None)
                    os.environ.pop("SGLANG_CUSTOM_MEM_POOL", None)
                    os.environ.pop("SGLANG_MOONCAKE_CUSTOM_MEM_POOL", None)
                    target, draft = Path(folder) / "target", Path(folder) / "draft"
                    self._write_nvfp4_checkpoint(target, standalone_quant_config)
                    draft.mkdir()
                    (draft / "config.json").write_text(
                        json.dumps(
                            {
                                "model_type": "qwen3",
                                "architectures": ["DFlash2DraftModel"],
                                "hidden_size": 4096,
                                "num_hidden_layers": 5,
                                "num_attention_heads": 32,
                                "num_key_value_heads": 8,
                                "head_dim": 128,
                                "vocab_size": 202048,
                                "dflash_config": {
                                    "block_size": 16,
                                    "selector_rank": 256,
                                },
                            }
                        )
                    )
                    with (
                        override_platform(
                            is_cuda=True,
                            is_hip=False,
                            is_sm100=platform == "blackwell",
                            is_sm90=platform == "hopper",
                            is_blackwell=platform == "blackwell",
                        ),
                        patch(
                            "sglang.srt.arg_groups.memory_hook.get_device_memory_capacity",
                            return_value=183000,
                        ),
                        # The CUDA default prefill graph; it probes torch, and the CPU
                        # suite has no device.
                        patch(
                            "sglang.srt.model_executor.cuda_graph_config.default_prefill_backend",
                            return_value=Backend.BREAKABLE,
                        ),
                    ):
                        args = ServerArgs(
                            model_path=str(target),
                            device="cuda",
                            tp_size=4,
                            ep_size=4,
                            enable_layernorm_sp=platform == "blackwell",
                            speculative_algorithm="DFLASH",
                            speculative_draft_model_path=str(draft),
                        )
                        args.resolve_once()
                        self.assertEqual(
                            resolution_result(args, "quantization"), "modelopt_fp4"
                        )
                        self.assertEqual(
                            resolution_result(args, "moe_runner_backend"),
                            "flashinfer_trtllm"
                            if platform == "blackwell"
                            else "marlin",
                        )
                        decision = args._auto_kv_sizing_decision
                        self.assertEqual(decision.active, platform == "blackwell")
                        if decision.active:
                            # The 1536 MiB floor plus TP4 slack, then the 8 GiB VLM reserve.
                            self.assertAlmostEqual(
                                resolution_result(args, "mem_fraction_static"),
                                round((183000 - (1536 + 4 / 8 * 1024)) / 183000, 3)
                                - 8 * 1024 / 183000,
                            )
                        self.assertEqual(
                            resolution_result(
                                args, "speculative_draft_attention_backend"
                            ),
                            "fa4",
                        )
                        self.assertEqual(
                            resolution_result(args, "speculative_num_draft_tokens"), 8
                        )
                        self.assertEqual(
                            resolution_result(args, "enable_megamoe_for_layernorm_sp"),
                            platform == "blackwell",
                        )
                        self.assertTrue(
                            envs.SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION.get()
                        )

    def test_expert_lora_takes_precedence_over_the_nvfp4_runner_default(self):
        """Expert LoRA must claim auto before Muse Spark selects FlashInfer."""
        with (
            tempfile.TemporaryDirectory() as model,
            patch.dict(os.environ),
            override_platform(
                is_cuda=True,
                is_hip=False,
                is_sm100=True,
                is_sm90=False,
                is_blackwell=True,
            ),
            patch(
                "sglang.srt.arg_groups.memory_hook.get_device_memory_capacity",
                return_value=183000,
            ),
        ):
            # Rust-server mode refuses --enable-lora before the MoE runner choice this
            # test checks, so pin the mode against an inherited SGLANG_RUST_SERVER=1.
            self.enterContext(envs.SGLANG_RUST_SERVER.override(False))
            self._write_nvfp4_checkpoint(Path(model))
            args = ServerArgs(
                model_path=model,
                device="cuda",
                tp_size=4,
                ep_size=4,
                enable_lora=True,
                lora_backend="triton_v2",
                max_lora_rank=16,
                lora_target_modules=["gate_up_proj", "down_proj"],
            )
            args.resolve_once()
            self.assertEqual(
                resolution_result(args, "moe_runner_backend"), "lora_marlin"
            )

    def test_megamoe_cli_distinguishes_auto_from_explicit_disable(self):
        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        for flags, expected in (
            ([], None),
            (["--enable-megamoe-for-layernorm-sp"], True),
            (["--no-enable-megamoe-for-layernorm-sp"], False),
        ):
            with self.subTest(flags=flags):
                args = ServerArgs.from_cli_args(
                    parser.parse_args(["--model-path", "dummy", *flags])
                )
                self.assertIs(args.enable_megamoe_for_layernorm_sp, expected)


class TestPrepareServerArgs(CustomTestCase):
    def test_optimistic_prefill_allows_l2_write_through_only(self):
        for policy, expected in (
            ("write_back", 2),
            ("write_through", 2),
            ("write_through_selective", 0),
        ):
            with self.subTest(policy=policy):
                args = ServerArgs(
                    model_path="dummy",
                    disaggregation_mode="prefill",
                    optimistic_prefill_attempts=2,
                    enable_hierarchical_cache=True,
                    hicache_write_policy=policy,
                )
                handle_other_validations(args)
                self.assertEqual(
                    resolution_result(args, "optimistic_prefill_attempts"), expected
                )

    def test_radix_eviction_policy_explicitness_is_preserved(self):
        omitted = prepare_server_args(["--model-path", "dummy"])
        separated = prepare_server_args(
            ["--model-path", "dummy", "--radix-eviction-policy", "lru"]
        )
        joined = prepare_server_args(
            ["--model-path", "dummy", "--radix-eviction-policy=lru"]
        )
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write("model-path: dummy\nradix-eviction-policy: lru\n")
            config_path = f.name
        self.addCleanup(os.unlink, config_path)
        configured = prepare_server_args(["--config", config_path])

        self.assertFalse(omitted._radix_eviction_policy_explicitly_set)
        self.assertTrue(separated._radix_eviction_policy_explicitly_set)
        self.assertTrue(joined._radix_eviction_policy_explicitly_set)
        self.assertTrue(configured._radix_eviction_policy_explicitly_set)

    def test_elastic_ep_backend_none_leaves_elastic_ep_off(self):
        """`--elastic-ep-backend none` is the documented off choice: it must
        resolve to None, which is what every reader tests, on the command line
        and in a config file."""
        cases = (
            (None, [], None),
            (None, ["--elastic-ep-backend", "none"], None),
            (None, ["--elastic-ep-backend=none"], None),
            ("elastic-ep-backend: none\n", [], None),
            (None, ["--elastic-ep-backend", "nixl"], "nixl"),
            ("elastic-ep-backend: mooncake\n", [], "mooncake"),
        )
        for config, cli, expected in cases:
            with self.subTest(config=config, cli=cli):
                argv = ["--model-path", "dummy", *cli]
                if config is not None:
                    with tempfile.NamedTemporaryFile(
                        mode="w", suffix=".yaml", delete=False
                    ) as f:
                        f.write(config)
                    self.addCleanup(os.unlink, f.name)
                    argv += ["--config", f.name]
                self.assertEqual(prepare_server_args(argv).elastic_ep_backend, expected)

    def test_monokernel_flags_in_config_and_cli(self):
        """--enable-amd-monokernel and --enable-megakernel parse the same
        from the command line and from a config file."""
        cases = (
            ("enable-amd-monokernel: true\n", [], (True, False)),
            ("enable-amd-monokernel: false\n", [], (False, False)),
            ("enable-megakernel: true\n", [], (False, True)),
            (None, ["--enable-amd-monokernel"], (True, False)),
            (None, ["--enable-megakernel"], (False, True)),
        )
        for config, cli, expected in cases:
            with self.subTest(config=config, cli=cli):
                argv = ["--model-path", "dummy", *cli]
                if config is not None:
                    with tempfile.NamedTemporaryFile(
                        mode="w", suffix=".yaml", delete=False
                    ) as f:
                        f.write(config)
                    self.addCleanup(os.unlink, f.name)
                    argv += ["--config", f.name]
                args = prepare_server_args(argv)
                self.assertEqual(
                    (args.enable_amd_monokernel, args.enable_megakernel),
                    expected,
                )

    def test_ple_embedding_offload_rejects_generic_weight_offload(self):
        for generic_offload in (
            {"cpu_offload_gb": 1},
            {"offload_group_size": 1},
        ):
            with (
                self.subTest(generic_offload=generic_offload),
                self.assertRaisesRegex(
                    ValueError, "ple-offload-embedding cannot be combined"
                ),
            ):
                ServerArgs(
                    model_path="dummy",
                    ple_offload_embedding=True,
                    **generic_offload,
                ).resolve_once()

    def test_weight_cache_allows_a_static_expert_layout(self):
        args = ServerArgs(
            model_path="dummy",
            weight_cache_mode="daemon",
            ep_num_redundant_experts=2,
        )

        # This validation runs before model construction and should allow the
        # daemon to build the same static expert layout as the engine.
        handle_load_format(args)

    def test_weight_cache_refuses_eplb(self):
        for mode in ("daemon", "client"):
            args = ServerArgs(
                model_path="dummy",
                weight_cache_mode=mode,
                enable_eplb=True,
            )
            with (
                self.subTest(mode=mode),
                self.assertRaisesRegex(ValueError, "--enable-eplb"),
            ):
                handle_load_format(args)

    def test_weight_cache_refuses_elastic_ep(self):
        for mode in ("daemon", "client"):
            args = ServerArgs(
                model_path="dummy",
                weight_cache_mode=mode,
                elastic_ep_backend="mooncake",
            )
            with (
                self.subTest(mode=mode),
                self.assertRaisesRegex(ValueError, "elastic EP"),
            ):
                handle_load_format(args)

    def test_eplb_recorder_mode_compatibility(self):
        def make_args(mode):
            return ServerArgs(
                model_path="dummy",
                tp_size=2,
                ep_size=2,
                enable_eplb=True,
                expert_distribution_recorder_mode=mode,
            )

        for mode in ("per_pass", "per_token"):
            with (
                self.subTest(mode=mode),
                self.assertRaisesRegex(
                    ValueError, "needs --expert-distribution-recorder-mode stat"
                ),
            ):
                handle_eplb_and_dispatch(make_args(mode))
        for mode in (None, "stat", "stat_approx"):
            with self.subTest(mode=mode):
                handle_eplb_and_dispatch(make_args(mode))

    def test_instanttensor_requires_cuda_device(self):
        for device in ("cpu", "xpu", "npu", "musa", "hpu", "mps"):
            with (
                self.subTest(device=device),
                self.assertRaisesRegex(
                    ValueError, "InstantTensor requires a CUDA-compatible device"
                ),
            ):
                ServerArgs(
                    model_path="dummy",
                    served_model_name="dummy",
                    device=device,
                    load_format="instanttensor",
                    chunked_prefill_size=-1,
                ).check_server_args()

    def test_gc_freeze_batch_trigger_rejects_invalid_values(self):
        for kwargs, message in (
            (dict(gc_freeze_after_batches=-1), "must be >= 0"),
            (dict(gc_freeze_every_batches=-1), "must be >= 0"),
            (dict(gc_freeze_every_batches=70), "requires --gc-freeze-after-batches"),
        ):
            with (
                self.subTest(**kwargs),
                self.assertRaisesRegex(ValueError, message),
            ):
                ServerArgs(
                    model_path="dummy",
                    served_model_name="dummy",
                    chunked_prefill_size=-1,
                    **kwargs,
                ).check_server_args()

    def test_disable_multimodal_rejects_enable_multimodal(self):
        with self.assertRaisesRegex(
            ValueError, "--disable-multimodal cannot be combined"
        ):
            ServerArgs(
                model_path="dummy",
                served_model_name="dummy",
                enable_multimodal=True,
                disable_multimodal=True,
                chunked_prefill_size=-1,
            ).check_server_args()

    def test_instanttensor_device_check_allows_cuda_and_other_loaders(self):
        for device, load_format in (
            ("cuda", "instanttensor"),
            ("cpu", "auto"),
            ("cpu", "safetensors"),
        ):
            with self.subTest(device=device, load_format=load_format):
                ServerArgs(
                    model_path="dummy",
                    served_model_name="dummy",
                    device=device,
                    load_format=load_format,
                    chunked_prefill_size=-1,
                ).check_server_args()

    @staticmethod
    def _check_with_custom_mem_pool(device: str, pool: str) -> None:
        with patch.dict(os.environ, {"SGLANG_CUSTOM_MEM_POOL": pool}):
            ServerArgs(
                model_path="dummy",
                served_model_name="dummy",
                device=device,
                chunked_prefill_size=-1,
            ).check_server_args()

    def test_mooncake_custom_mem_pool_rejected_on_xpu(self):
        """XPU has no CUDA allocator for Mooncake's pools; fail at startup."""
        for pool in ("INTRA_NODE_NVLINK", "NVLINK"):
            with (
                self.subTest(pool=pool),
                self.assertRaisesRegex(
                    ValueError, "SGLANG_CUSTOM_MEM_POOL is not supported"
                ),
            ):
                self._check_with_custom_mem_pool("xpu", pool)

    def test_mooncake_custom_mem_pool_check_is_xpu_only(self):
        """Other devices keep their behaviour, and a disabling value passes on XPU."""
        for device, pool in (
            ("cuda", "INTRA_NODE_NVLINK"),
            ("npu", "INTRA_NODE_NVLINK"),
            ("xpu", "False"),
        ):
            with self.subTest(device=device, pool=pool):
                self._check_with_custom_mem_pool(device, pool)

    def test_mlu_disables_custom_all_reduce_by_default(self):
        """MLU must not enable unsupported Custom AllReduce by default."""
        from sglang.srt.environ import envs
        from sglang.srt.platforms.cuda import CudaSRTPlatform
        from sglang.srt.platforms.mlu import MluSRTPlatform
        from sglang.srt.runtime_context import get_exec, publish, reset_context

        self.addCleanup(reset_context)
        with (
            tempfile.TemporaryDirectory() as model_path,
            patch.dict(os.environ),
            envs.SGLANG_USE_HND_KVCACHE.override(None),
            patch(
                "sglang.srt.arg_groups.memory_hook.get_device_memory_capacity",
                return_value=None,
            ),
        ):
            envs.SGLANG_USE_HND_KVCACHE.clear()
            Path(model_path, "config.json").write_text(
                json.dumps(
                    {"model_type": "llama", "architectures": ["LlamaForCausalLM"]}
                )
            )
            cases = (
                (
                    "mlu",
                    True,
                    {
                        "is_mlu": True,
                        "is_cuda": False,
                        "is_hip": False,
                        "is_sail": False,
                    },
                    MluSRTPlatform(),
                ),
                (
                    "cuda",
                    False,
                    {
                        "is_mlu": False,
                        "is_cuda": True,
                        "is_hip": False,
                        "is_sail": False,
                    },
                    CudaSRTPlatform(),
                ),
            )
            for device, disabled, platform_facts, platform_obj in cases:
                with (
                    self.subTest(device=device),
                    override_platform(**platform_facts),
                    patch(
                        "sglang.srt.arg_groups.model_override_base.current_platform",
                        platform_obj,
                    ),
                    patch("sglang.srt.platforms.current_platform", platform_obj),
                ):
                    args = ServerArgs(
                        model_path=model_path, device=device, random_seed=42
                    )
                    publish(args, role="scheduler")
                    self.assertIs(get_exec().comm.disable_custom_all_reduce, disabled)

    def test_enable_w4a4_mxfp4_megamoe_preserves_legacy_deepgemm_env(self):
        deepgemm_env = {
            "DG_USE_FP4_ACTS": "0",
            "DG_USE_MXF4_KIND": "0",
        }
        with patch.dict(os.environ, deepgemm_env, clear=False):
            try:
                args = prepare_server_args(
                    ["--model-path", "dummy", "--enable-w4a4-mxfp4-megamoe"]
                )
            except SystemExit as exc:
                self.fail(
                    "--enable-w4a4-mxfp4-megamoe must be accepted by the CLI "
                    f"parser, got SystemExit({exc.code})"
                )

            args.resolve_once()

            self.assertTrue(resolution_result(args, "enable_w4a4_mxfp4_megamoe"))
            self.assertEqual(os.environ["DG_USE_FP4_ACTS"], "0")
            self.assertEqual(os.environ["DG_USE_MXF4_KIND"], "0")

    def test_speculative_w4a4_mxfp4_megamoe_is_tri_state(self):
        # Unset must stay None, not False: None is what lets the draft inherit
        # --enable-w4a4-mxfp4-megamoe.
        for flag, expected in (
            ([], None),
            (["--speculative-enable-w4a4-mxfp4-megamoe"], True),
            (["--no-speculative-enable-w4a4-mxfp4-megamoe"], False),
        ):
            with self.subTest(flag=flag):
                args = prepare_server_args(
                    ["--model-path", "dummy", "--enable-w4a4-mxfp4-megamoe", *flag]
                )
                args.resolve_once()
                self.assertIs(
                    resolution_result(args, "speculative_enable_w4a4_mxfp4_megamoe"),
                    expected,
                )

    def test_megamoe_rejects_two_batch_overlap(self):
        # The fused kernel has no dispatch/combine split for the TBO ops to call.
        with override_platform(is_cuda=True, is_sm90=False, is_sm100=True):
            args = ServerArgs(
                model_path="dummy",
                moe_a2a_backend="megamoe",
                enable_two_batch_overlap=True,
            )
            with self.assertRaisesRegex(ValueError, "overlap"):
                args.resolve_once()

    def test_megamoe_requires_sm90_or_sm100(self):
        # is_hip is pinned as well: override_platform only replaces the facts it is
        # given, so on a ROCm host these would otherwise describe a machine that is
        # both CUDA and HIP, and megamoe's ROCm arm would answer instead.
        with override_platform(
            is_cuda=True, is_sm90=False, is_sm100=False, is_hip=False
        ):
            args = ServerArgs(model_path="dummy", moe_a2a_backend="megamoe")
            with self.assertRaisesRegex(ValueError, "SM90"):
                args.resolve_once()
        with override_platform(
            is_cuda=False, is_sm90=False, is_sm100=False, is_hip=False
        ):
            args = ServerArgs(model_path="dummy", moe_a2a_backend="megamoe")
            with self.assertRaisesRegex(ValueError, "CUDA"):
                args.resolve_once()
        with override_platform(
            is_cuda=True, is_sm90=False, is_sm100=True, is_hip=False
        ):
            ServerArgs(model_path="dummy", moe_a2a_backend="megamoe").resolve_once()

    def test_megamoe_token_budget_must_cover_chunked_prefill(self):
        from sglang.srt.arg_groups.mega_moe_hook import validate_mega_moe_token_budget
        from sglang.srt.environ import envs

        with override_platform(
            is_cuda=True, is_sm90=False, is_sm100=True, is_hip=False
        ):
            args = ServerArgs(
                model_path="dummy",
                moe_a2a_backend="megamoe",
                chunked_prefill_size=16384,
            )
            args.resolve_once()
            with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(
                8192
            ):
                with self.assertRaisesRegex(ValueError, "required_per_rank=16384"):
                    validate_mega_moe_token_budget(
                        args, "Qwen3MoeForCausalLM", has_state_cache=False
                    )
            with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(
                16384
            ):
                validate_mega_moe_token_budget(
                    args, "Qwen3MoeForCausalLM", has_state_cache=False
                )

    def test_megamoe_token_budget_uses_resolved_dp_chunked_prefill(self):
        from sglang.srt.arg_groups.mega_moe_hook import validate_mega_moe_token_budget
        from sglang.srt.environ import envs

        with override_platform(
            is_cuda=True, is_sm90=False, is_sm100=True, is_hip=False
        ):
            args = ServerArgs(
                model_path="dummy",
                moe_a2a_backend="megamoe",
                tp_size=2,
                attn_dp_size=2,
            )
            per_rank_chunked_prefill_size = 8192
            declare_resolution(
                args,
                "test_data_parallelism",
                chunked_prefill_size=per_rank_chunked_prefill_size,
            )

            with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(
                per_rank_chunked_prefill_size
            ):
                validate_mega_moe_token_budget(
                    args, "Qwen3MoeForCausalLM", has_state_cache=False
                )
            with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(
                per_rank_chunked_prefill_size // 2
            ):
                with self.assertRaisesRegex(
                    ValueError, f"required_per_rank={per_rank_chunked_prefill_size}"
                ):
                    validate_mega_moe_token_budget(
                        args, "Qwen3MoeForCausalLM", has_state_cache=False
                    )

            # TP16 / DP2 shards the same DP-local chunk across eight ranks.
            cap = envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK
            for ep_size, cp_size, required in (
                (16, 1, 1024),
                (8, 1, 1024),
                (16, 2, 8192),
            ):
                with self.subTest(ep_size=ep_size, cp_size=cp_size):
                    declare_resolution(
                        args,
                        "test_megamoe_sp_moe_budget",
                        tp_size=16,
                        ep_size=ep_size,
                        attn_cp_size=cp_size,
                    )
                    with cap.override(required):
                        validate_mega_moe_token_budget(
                            args, "Qwen3MoeForCausalLM", has_state_cache=False
                        )
                    with (
                        cap.override(required - 1),
                        self.assertRaisesRegex(
                            ValueError, f"required_per_rank={required}"
                        ),
                    ):
                        validate_mega_moe_token_budget(
                            args, "Qwen3MoeForCausalLM", has_state_cache=False
                        )

            for prefill_cfg, required in (
                (PhaseConfig(backend=Backend.DISABLED, bs=[8192, 16384]), 1024),
                (PhaseConfig(backend=Backend.BREAKABLE, bs=[8192, 16384]), 2048),
                (PhaseConfig(backend=Backend.BREAKABLE, max_bs=16384), 2048),
                (
                    PhaseConfig(backend=Backend.BREAKABLE, bs=[8192], max_bs=16384),
                    1024,
                ),
            ):
                with self.subTest(prefill_cfg=prefill_cfg):
                    declare_resolution(
                        args,
                        "test_megamoe_sp_moe_capture_budget",
                        attn_cp_size=1,
                        disaggregation_mode="prefill",
                        max_prefill_tokens=per_rank_chunked_prefill_size,
                        cuda_graph_config=CudaGraphConfig(prefill=prefill_cfg),
                    )
                    with cap.override(required):
                        validate_mega_moe_token_budget(
                            args,
                            "KimiK31ForConditionalGeneration",
                            has_state_cache=True,
                        )
                    with (
                        cap.override(required - 1),
                        self.assertRaisesRegex(
                            ValueError, f"required_per_rank={required}"
                        ),
                    ):
                        validate_mega_moe_token_budget(
                            args,
                            "KimiK31ForConditionalGeneration",
                            has_state_cache=True,
                        )

    def test_megamoe_qwen3_eager_decode_and_automatic_pool(self):
        from sglang.srt.arg_groups.mega_moe_hook import validate_mega_moe_token_budget
        from sglang.srt.environ import envs

        cap = envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK
        with override_platform(
            is_cuda=True, is_sm90=False, is_sm100=True, is_hip=False
        ):
            args = ServerArgs(
                model_path="dummy",
                moe_a2a_backend="megamoe",
                tp_size=4,
                attn_dp_size=2,
                max_running_requests=1024,
            )
            declare_resolution(
                args,
                "test_qwen3_eager_decode",
                chunked_prefill_size=256,
                cuda_graph_config=CudaGraphConfig(
                    decode=PhaseConfig(backend=Backend.FULL, max_bs=64)
                ),
            )
            with (
                cap.override(128),
                self.assertRaisesRegex(
                    ValueError, "largest decode / verify rows on one rank = 256"
                ),
            ):
                validate_mega_moe_token_budget(
                    args, "Qwen3MoeForCausalLM", has_state_cache=False
                )
            with cap.override(256):
                validate_mega_moe_token_budget(
                    args, "Qwen3MoeForCausalLM", has_state_cache=False
                )
            declare_resolution(
                args,
                "test_qwen3_prefill_only",
                disaggregation_mode="prefill",
            )
            with cap.override(128):
                validate_mega_moe_token_budget(
                    args, "Qwen3MoeForCausalLM", has_state_cache=False
                )

            auto_pool = ServerArgs(
                model_path="dummy",
                moe_a2a_backend="megamoe",
                tp_size=4,
                attn_dp_size=2,
            )
            declare_resolution(
                auto_pool,
                "test_qwen3_auto_pool",
                chunked_prefill_size=256,
                cuda_graph_config=CudaGraphConfig(
                    decode=PhaseConfig(backend=Backend.FULL, max_bs=64)
                ),
            )
            with (
                cap.override(128),
                self.assertRaisesRegex(
                    ValueError,
                    r"largest decode / verify rows on one rank = 2048.*automatic",
                ),
            ):
                validate_mega_moe_token_budget(
                    auto_pool, "Qwen3MoeForCausalLM", has_state_cache=False
                )
            with cap.override(2048):
                validate_mega_moe_token_budget(
                    auto_pool, "Qwen3MoeForCausalLM", has_state_cache=False
                )

    def test_megamoe_kimi_automatic_request_pool_bound(self):
        from sglang.srt.arg_groups.mega_moe_hook import validate_mega_moe_token_budget
        from sglang.srt.environ import envs

        cap = envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK
        with override_platform(
            is_cuda=True, is_sm90=False, is_sm100=True, is_hip=False
        ):
            args = ServerArgs(
                model_path="dummy",
                moe_a2a_backend="megamoe",
                tp_size=4,
                attn_dp_size=2,
                ep_size=4,
            )
            declare_resolution(
                args,
                "test_kimi_auto_pool",
                chunked_prefill_size=256,
                max_prefill_tokens=512,
                cuda_graph_config=CudaGraphConfig(
                    decode=PhaseConfig(backend=Backend.FULL, max_bs=64)
                ),
            )
            with (
                cap.override(128),
                self.assertRaisesRegex(
                    ValueError,
                    r"largest decode / verify rows on one rank = 2048.*automatic",
                ),
            ):
                validate_mega_moe_token_budget(
                    args, "KimiK31ForConditionalGeneration", has_state_cache=True
                )
            with cap.override(2048):
                validate_mega_moe_token_budget(
                    args, "KimiK31ForConditionalGeneration", has_state_cache=True
                )
            declare_resolution(
                args,
                "test_kimi_explicit_requests",
                max_running_requests=256,
            )
            with cap.override(128):
                validate_mega_moe_token_budget(
                    args, "KimiK31ForConditionalGeneration", has_state_cache=True
                )

    def test_megamoe_adaptive_speculative_max_draft_width(self):
        from sglang.srt.arg_groups.mega_moe_hook import validate_mega_moe_token_budget
        from sglang.srt.environ import envs

        cap = envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK
        with (
            override_platform(is_cuda=True, is_sm90=False, is_sm100=True, is_hip=False),
            tempfile.NamedTemporaryFile("w", suffix=".json") as f,
        ):
            json.dump({"1": {"candidate_steps": [1, 3, 7]}}, f)
            f.flush()
            args = ServerArgs(
                model_path="dummy",
                moe_a2a_backend="megamoe",
                tp_size=4,
                attn_dp_size=1,
                ep_size=4,
                max_running_requests=128,
                disaggregation_mode="decode",
                speculative_algorithm="EAGLE",
                speculative_adaptive=True,
                speculative_adaptive_config=f.name,
                speculative_eagle_topk=1,
                speculative_num_steps=3,
                speculative_num_draft_tokens=4,
            )
            declare_resolution(
                args,
                "test_adaptive_spec_decode",
                cuda_graph_config=CudaGraphConfig(
                    decode=PhaseConfig(backend=Backend.FULL, max_bs=128)
                ),
            )
            # Adaptive candidate_steps=[1, 3, 7] reaches 8 tokens/req:
            # 128 * 8 / 4 = 256 rows per rank.
            with (
                cap.override(128),
                self.assertRaisesRegex(
                    ValueError, "largest decode / verify rows on one rank = 256"
                ),
            ):
                validate_mega_moe_token_budget(
                    args, "Qwen3MoeForCausalLM", has_state_cache=False
                )
            with cap.override(256):
                validate_mega_moe_token_budget(
                    args, "Qwen3MoeForCausalLM", has_state_cache=False
                )

    def test_megamoe_explicit_mamba_state_cache_caps_auto_pool(self):
        from sglang.srt.arg_groups.mega_moe_hook import validate_mega_moe_token_budget
        from sglang.srt.environ import envs

        cap = envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK
        with override_platform(
            is_cuda=True, is_sm90=False, is_sm100=True, is_hip=False
        ):
            # Hybrid Qwen3Next with --disable-radix-cache (ratio=1) and
            # --max-mamba-cache-size 128 holds at most 128 reqs (32 rows/rank).
            args = ServerArgs(
                model_path="dummy",
                moe_a2a_backend="megamoe",
                tp_size=4,
                attn_dp_size=1,
                ep_size=4,
                disable_radix_cache=True,
                max_mamba_cache_size=128,
            )
            declare_resolution(
                args,
                "test_qwen3_next_mamba_cap",
                chunked_prefill_size=128,
                cuda_graph_config=CudaGraphConfig(
                    decode=PhaseConfig(backend=Backend.FULL, max_bs=64)
                ),
            )
            with cap.override(128):
                validate_mega_moe_token_budget(
                    args, "Qwen3NextForCausalLM", has_state_cache=True
                )

            # With DP2 and radix cache enabled (ratio=3), 300 slots partition to
            # 150/worker -> 50 reqs/worker -> ceil_align(50, 4) / 4 = 13 rows/rank.
            dp_mamba = ServerArgs(
                model_path="dummy",
                moe_a2a_backend="megamoe",
                tp_size=8,
                attn_dp_size=2,
                ep_size=8,
                disable_radix_cache=False,
                max_mamba_cache_size=300,
                disaggregation_mode="decode",
            )
            with cap.override(13):
                validate_mega_moe_token_budget(
                    dp_mamba, "Qwen3NextForCausalLM", has_state_cache=True
                )
            with (
                cap.override(12),
                self.assertRaisesRegex(
                    ValueError, "largest decode / verify rows on one rank = 13"
                ),
            ):
                validate_mega_moe_token_budget(
                    dp_mamba, "Qwen3NextForCausalLM", has_state_cache=True
                )

    def test_megamoe_unified_memory_state_slot_strategy_bound(self):
        from sglang.srt.arg_groups.mega_moe_hook import validate_mega_moe_token_budget
        from sglang.srt.environ import envs
        from sglang.srt.mem_cache.kv.state_policy import StateSlotStrategy

        cap = envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK
        # PD decode with radix cache, overlap, and extra_buffer: unified
        # StateSlotStrategy(decode_only=True) uses 3 slots/req (1 live + 2
        # tracking), while static pools use 5 (3 base + 2 tracking).
        unified_strategy = StateSlotStrategy(
            radix_cache=True,
            decode_only=True,
            extra_buffer=True,
            overlap=True,
        )
        self.assertEqual(unified_strategy.slots_per_request(), 3)
        expected_unified_reqs = 1920 // unified_strategy.slots_per_request()
        self.assertEqual(expected_unified_reqs, 640)

        with (
            override_platform(is_cuda=True, is_sm90=False, is_sm100=True, is_hip=False),
            envs.SGLANG_DECODE_STATE_FREE_RADIX.override(False),
        ):
            unified = ServerArgs(
                model_path="dummy",
                moe_a2a_backend="megamoe",
                tp_size=4,
                attn_dp_size=1,
                ep_size=4,
                enable_unified_memory=True,
                disaggregation_mode="decode",
                disaggregation_decode_enable_radix_cache=True,
                disable_radix_cache=False,
                mamba_radix_cache_strategy="extra_buffer",
                disable_overlap_schedule=False,
                max_mamba_cache_size=1920,
                max_running_requests=640,
            )
            declare_resolution(
                unified,
                "test_qwen3_next_unified_state_cap",
                cuda_graph_config=CudaGraphConfig(
                    decode=PhaseConfig(backend=Backend.FULL, max_bs=640),
                    prefill=PhaseConfig(backend=Backend.DISABLED),
                ),
            )
            # Unified retains 640 reqs -> 640 / 4 = 160 sparse-FFN rows/rank.
            with (
                cap.override(128),
                self.assertRaisesRegex(
                    ValueError, "largest decode / verify rows on one rank = 160"
                ),
            ):
                validate_mega_moe_token_budget(
                    unified, "Qwen3NextForCausalLM", has_state_cache=True
                )
            with cap.override(160):
                validate_mega_moe_token_budget(
                    unified, "Qwen3NextForCausalLM", has_state_cache=True
                )

            # Static pool with the same settings uses 5 slots/req -> 384 reqs
            # -> 96 rows/rank.
            static = ServerArgs(
                model_path="dummy",
                moe_a2a_backend="megamoe",
                tp_size=4,
                attn_dp_size=1,
                ep_size=4,
                enable_unified_memory=False,
                disaggregation_mode="decode",
                disaggregation_decode_enable_radix_cache=True,
                disable_radix_cache=False,
                mamba_radix_cache_strategy="extra_buffer",
                disable_overlap_schedule=False,
                max_mamba_cache_size=1920,
                max_running_requests=640,
            )
            declare_resolution(
                static,
                "test_qwen3_next_static_state_cap",
                cuda_graph_config=CudaGraphConfig(
                    decode=PhaseConfig(backend=Backend.FULL, max_bs=640),
                    prefill=PhaseConfig(backend=Backend.DISABLED),
                ),
            )
            with cap.override(96):
                validate_mega_moe_token_budget(
                    static, "Qwen3NextForCausalLM", has_state_cache=True
                )
            with (
                cap.override(95),
                self.assertRaisesRegex(
                    ValueError, "largest decode / verify rows on one rank = 96"
                ),
            ):
                validate_mega_moe_token_budget(
                    static, "Qwen3NextForCausalLM", has_state_cache=True
                )

    def test_megamoe_kv_total_tokens_caps_auto_pool(self):
        from sglang.srt.arg_groups.mega_moe_hook import validate_mega_moe_token_budget
        from sglang.srt.environ import envs

        cap = envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK
        with override_platform(
            is_cuda=True, is_sm90=False, is_sm100=True, is_hip=False
        ):
            args = ServerArgs(
                model_path="dummy",
                moe_a2a_backend="megamoe",
                tp_size=4,
                attn_dp_size=2,
                max_total_tokens=2048,
            )
            declare_resolution(
                args,
                "test_qwen3_kv_limited_pool",
                chunked_prefill_size=256,
                cuda_graph_config=CudaGraphConfig(
                    decode=PhaseConfig(backend=Backend.FULL, max_bs=64)
                ),
            )
            with cap.override(512):
                validate_mega_moe_token_budget(
                    args, "Qwen3MoeForCausalLM", has_state_cache=False
                )
            with (
                cap.override(511),
                self.assertRaisesRegex(
                    ValueError, "largest decode / verify rows on one rank = 512"
                ),
            ):
                validate_mega_moe_token_budget(
                    args, "Qwen3MoeForCausalLM", has_state_cache=False
                )

    def test_megamoe_minimax_trtllm_decode_and_prefill_graph_buckets(self):
        from sglang.srt.arg_groups.mega_moe_hook import validate_mega_moe_token_budget
        from sglang.srt.environ import envs

        cap = envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK
        with override_platform(
            is_cuda=True, is_sm90=False, is_sm100=True, is_hip=False
        ):
            minimax_decode = ServerArgs(
                model_path="dummy",
                moe_a2a_backend="megamoe",
                moe_runner_backend="flashinfer_trtllm_routed",
                tp_size=4,
                attn_dp_size=1,
                ep_size=4,
                disaggregation_mode="decode",
            )
            with cap.override(256):
                validate_mega_moe_token_budget(
                    minimax_decode, "MiniMaxM3SparseForCausalLM", has_state_cache=False
                )
            # Explicitly enabled breakable prefill capture on a decode worker
            # still runs EXTEND through MegaMoE (2048 / 4 = 512 rows/rank).
            declare_resolution(
                minimax_decode,
                "test_minimax_decode_prefill_graph",
                cuda_graph_config=CudaGraphConfig(
                    prefill=PhaseConfig(backend=Backend.BREAKABLE, bs=[2048])
                ),
            )
            with (
                cap.override(256),
                self.assertRaisesRegex(
                    ValueError, "largest prefill graph rows on one rank = 512"
                ),
            ):
                validate_mega_moe_token_budget(
                    minimax_decode, "MiniMaxM3SparseForCausalLM", has_state_cache=False
                )
            with cap.override(512):
                validate_mega_moe_token_budget(
                    minimax_decode, "MiniMaxM3SparseForCausalLM", has_state_cache=False
                )
            declare_resolution(
                minimax_decode,
                "test_minimax_spec_verify",
                cuda_graph_config=CudaGraphConfig(
                    prefill=PhaseConfig(backend=Backend.DISABLED)
                ),
                speculative_algorithm="EAGLE",
                speculative_num_draft_tokens=4,
            )
            with (
                cap.override(256),
                self.assertRaisesRegex(
                    ValueError, "largest decode / verify rows on one rank"
                ),
            ):
                validate_mega_moe_token_budget(
                    minimax_decode, "MiniMaxM3SparseForCausalLM", has_state_cache=False
                )

    def test_megamoe_tp4_dp1_decode_sharding_and_unpadded_opt_out(self):
        from sglang.srt.arg_groups.mega_moe_hook import validate_mega_moe_token_budget
        from sglang.srt.environ import envs

        cap = envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK
        with override_platform(
            is_cuda=True, is_sm90=False, is_sm100=True, is_hip=False
        ):
            tp4_decode = ServerArgs(
                model_path="dummy",
                moe_a2a_backend="megamoe",
                tp_size=4,
                attn_dp_size=1,
                ep_size=4,
                max_running_requests=1024,
                disaggregation_mode="decode",
            )
            with cap.override(256):
                validate_mega_moe_token_budget(
                    tp4_decode, "Qwen3MoeForCausalLM", has_state_cache=False
                )
            with (
                cap.override(255),
                self.assertRaisesRegex(
                    ValueError, "largest decode / verify rows on one rank = 256"
                ),
            ):
                validate_mega_moe_token_budget(
                    tp4_decode, "Qwen3MoeForCausalLM", has_state_cache=False
                )
            declare_resolution(
                tp4_decode,
                "test_tp4_unpadded_decode",
                disable_attn_tp_gather=True,
            )
            with (
                cap.override(256),
                self.assertRaisesRegex(
                    ValueError, "largest decode / verify rows on one rank = 1024"
                ),
            ):
                validate_mega_moe_token_budget(
                    tp4_decode, "Qwen3MoeForCausalLM", has_state_cache=False
                )
            with cap.override(1024):
                validate_mega_moe_token_budget(
                    tp4_decode, "Qwen3MoeForCausalLM", has_state_cache=False
                )

    def test_megamoe_dp_disable_attn_tp_gather_ernie_vs_sparse_ffn(self):
        from sglang.srt.arg_groups.mega_moe_hook import validate_mega_moe_token_budget
        from sglang.srt.configs.ernie55 import ERNIE5_5_MOE_ARCH
        from sglang.srt.environ import envs

        cap = envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK
        with override_platform(
            is_cuda=True, is_sm90=False, is_sm100=True, is_hip=False
        ):
            unsharded = ServerArgs(
                model_path="dummy",
                moe_a2a_backend="megamoe",
                tp_size=4,
                attn_dp_size=2,
                disable_attn_tp_gather=True,
                enable_dp_lm_head=True,
                moe_dense_tp_size=1,
                disaggregation_mode="prefill",
            )
            declare_resolution(
                unsharded,
                "test_unsharded_prefill",
                chunked_prefill_size=2048,
            )
            with (
                cap.override(1024),
                self.assertRaisesRegex(ValueError, "required_per_rank=4096"),
            ):
                validate_mega_moe_token_budget(
                    unsharded, ERNIE5_5_MOE_ARCH, has_state_cache=False
                )
            with (
                cap.override(2048),
                self.assertRaisesRegex(ValueError, "required_per_rank=4096"),
            ):
                validate_mega_moe_token_budget(
                    unsharded, ERNIE5_5_MOE_ARCH, has_state_cache=False
                )
            with cap.override(4096):
                validate_mega_moe_token_budget(
                    unsharded, ERNIE5_5_MOE_ARCH, has_state_cache=False
                )

            with cap.override(1024):
                validate_mega_moe_token_budget(
                    unsharded, "Qwen3MoeForCausalLM", has_state_cache=False
                )
            with (
                cap.override(1023),
                self.assertRaisesRegex(ValueError, "required_per_rank=1024"),
            ):
                validate_mega_moe_token_budget(
                    unsharded, "Qwen3MoeForCausalLM", has_state_cache=False
                )

            # With gathered buffer enabled, ERNIE shards prefill rows by attn_tp_size.
            declare_resolution(
                unsharded,
                "test_ernie_sharded_prefill",
                disable_attn_tp_gather=False,
            )
            with cap.override(1024):
                validate_mega_moe_token_budget(
                    unsharded, ERNIE5_5_MOE_ARCH, has_state_cache=False
                )

    def test_megamoe_materialized_prefill_bs_precedence(self):
        from sglang.srt.arg_groups.mega_moe_hook import validate_mega_moe_token_budget
        from sglang.srt.environ import envs

        cap = envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK
        with override_platform(
            is_cuda=True, is_sm90=False, is_sm100=True, is_hip=False
        ):
            materialized = ServerArgs(
                model_path="dummy",
                moe_a2a_backend="megamoe",
                tp_size=4,
                attn_dp_size=2,
                ep_size=4,
                disaggregation_mode="prefill",
            )
            declare_resolution(
                materialized,
                "test_materialized_prefill_bs",
                chunked_prefill_size=1024,
                max_prefill_tokens=1024,
                cuda_graph_config=CudaGraphConfig(
                    prefill=PhaseConfig(
                        backend=Backend.BREAKABLE,
                        bs=[1024],
                        max_bs=8192,
                    )
                ),
            )
            for arch in ("Qwen3MoeForCausalLM", "KimiK31ForConditionalGeneration"):
                with self.subTest(arch=arch):
                    with cap.override(512):
                        validate_mega_moe_token_budget(
                            materialized,
                            arch,
                            has_state_cache=arch == "KimiK31ForConditionalGeneration",
                        )
                    with (
                        cap.override(511),
                        self.assertRaisesRegex(ValueError, "required_per_rank=512"),
                    ):
                        validate_mega_moe_token_budget(
                            materialized,
                            arch,
                            has_state_cache=arch == "KimiK31ForConditionalGeneration",
                        )

    def test_megamoe_localized_deepseek_v4_eager_decode_bound(self):
        from sglang.srt.arg_groups.mega_moe_hook import validate_mega_moe_token_budget
        from sglang.srt.environ import envs

        cap = envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK
        localize = envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_LOCALIZE
        args = ServerArgs(
            model_path="dummy",
            moe_a2a_backend="megamoe",
            tp_size=8,
            attn_dp_size=2,
            ep_size=8,
            disaggregation_mode="decode",
            max_running_requests=2048,
        )
        declare_resolution(
            args,
            "test_localized_dsv4",
            cuda_graph_config=CudaGraphConfig(
                decode=PhaseConfig(backend=Backend.FULL, max_bs=512)
            ),
        )
        with override_platform(
            is_cuda=True, is_sm90=False, is_sm100=True, is_hip=False
        ):
            # Without localization, DeepSeek V4 falls back on eager decode
            # past the 512-request graph (512 / 4 = 128 rows/rank).
            with localize.override(False), cap.override(128):
                validate_mega_moe_token_budget(
                    args, "DeepseekV4ForCausalLM", has_state_cache=False
                )
            # With SM100 localization, eager decode has no fallback and needs
            # 1024 / 4 = 256 rows/rank for a full 1024-request worker.
            with localize.override(True):
                with (
                    cap.override(128),
                    self.assertRaisesRegex(
                        ValueError, "largest decode / verify rows on one rank = 256"
                    ),
                ):
                    validate_mega_moe_token_budget(
                        args, "DeepseekV4ForCausalLM", has_state_cache=False
                    )
                with cap.override(256):
                    validate_mega_moe_token_budget(
                        args, "DeepseekV4ForCausalLM", has_state_cache=False
                    )
        # SM90 does not localize experts even when the env var is set.
        with (
            override_platform(is_cuda=True, is_sm90=True, is_sm100=False, is_hip=False),
            localize.override(True),
            cap.override(128),
        ):
            validate_mega_moe_token_budget(
                args, "DeepseekV4ForCausalLM", has_state_cache=False
            )

    def test_megamoe_post_capture_kv_sizing_clamps_automatic_request_pool(self):
        from sglang.srt.arg_groups.mega_moe_hook import validate_mega_moe_token_budget
        from sglang.srt.configs.model_config import AttentionArch
        from sglang.srt.environ import envs

        cap = envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK
        auto_kv = envs.SGLANG_ENABLE_POST_CAPTURE_KV_SIZING
        args = ServerArgs(
            model_path="dummy",
            device="cuda",
            moe_a2a_backend="megamoe",
            tp_size=4,
            attn_dp_size=2,
            ep_size=4,
        )
        args._model_config = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["Qwen3NextForCausalLM"]),
            attention_arch=AttentionArch.MHA,
            context_len=32768,
            is_hybrid_swa=False,
        )
        args._raw_input = {"mem_fraction_static": None}
        declare_resolution(
            args,
            "test_post_capture_auto_pool",
            chunked_prefill_size=512,
            max_prefill_tokens=512,
            cuda_graph_config=CudaGraphConfig(
                decode=PhaseConfig(backend=Backend.FULL, max_bs=512),
                prefill=PhaseConfig(backend=Backend.BREAKABLE, bs=[512]),
            ),
        )
        with override_platform(
            is_cuda=True, is_sm90=False, is_sm100=True, is_hip=False
        ):
            # With non-unified post-capture KV sizing active on Blackwell,
            # resolve_max_num_reqs clamps each worker to decode max_bs=512
            # (256 rows/rank), so cap=512 (and cap=256) must be accepted.
            with cap.override(512):
                validate_mega_moe_token_budget(
                    args, "Qwen3NextForCausalLM", has_state_cache=True
                )
            with cap.override(256):
                validate_mega_moe_token_budget(
                    args, "Qwen3NextForCausalLM", has_state_cache=True
                )
            with (
                cap.override(255),
                self.assertRaisesRegex(
                    ValueError, "largest decode / verify rows on one rank = 256"
                ),
            ):
                validate_mega_moe_token_budget(
                    args, "Qwen3NextForCausalLM", has_state_cache=True
                )
            # When post-capture KV sizing is disabled, the automatic pool falls
            # back to 4096 requests/worker (2048 rows/rank).
            with (
                auto_kv.override(False),
                cap.override(512),
                self.assertRaisesRegex(
                    ValueError,
                    r"largest decode / verify rows on one rank = 2048.*automatic",
                ),
            ):
                validate_mega_moe_token_budget(
                    args, "Qwen3NextForCausalLM", has_state_cache=True
                )

    def test_megamoe_decode_worker_excludes_uncapturable_prefill_graph_buckets(self):
        from sglang.srt.arg_groups.mega_moe_hook import validate_mega_moe_token_budget
        from sglang.srt.environ import envs

        cap = envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK
        with override_platform(
            is_cuda=True, is_sm90=False, is_sm100=True, is_hip=False
        ):
            args = ServerArgs(
                model_path="dummy",
                moe_a2a_backend="megamoe",
                tp_size=4,
                attn_dp_size=2,
                disaggregation_mode="decode",
                max_running_requests=8,
                context_length=1024,
            )
            declare_resolution(
                args,
                "test_filtered_prefill_buckets",
                cuda_graph_config=CudaGraphConfig(
                    decode=PhaseConfig(backend=Backend.FULL, max_bs=4),
                    prefill=PhaseConfig(backend=Backend.BREAKABLE, bs=[1024, 8192]),
                ),
            )
            # 4 requests/worker * context_length 1024 = 4096 drops the 8192
            # bucket; the surviving 1024 bucket needs 512 rows/rank.
            with cap.override(512):
                validate_mega_moe_token_budget(
                    args, "Qwen3MoeForCausalLM", has_state_cache=False
                )
            with (
                cap.override(511),
                self.assertRaisesRegex(
                    ValueError, "largest prefill graph rows on one rank = 512"
                ),
            ):
                validate_mega_moe_token_budget(
                    args, "Qwen3MoeForCausalLM", has_state_cache=False
                )
            # If every configured bucket exceeds 4096, capture disables prefill
            # graphs so only the decode bound (ceil_div(4, 2) = 2) applies.
            declare_resolution(
                args,
                "test_all_prefill_buckets_dropped",
                cuda_graph_config=CudaGraphConfig(
                    decode=PhaseConfig(backend=Backend.FULL, max_bs=4),
                    prefill=PhaseConfig(backend=Backend.BREAKABLE, bs=[8192]),
                ),
            )
            with cap.override(2):
                validate_mega_moe_token_budget(
                    args, "Qwen3MoeForCausalLM", has_state_cache=False
                )

    def test_megamoe_token_budget_gate_by_arch_and_nvfp4(self):
        from sglang.srt.arg_groups.mega_moe_hook import mega_moe_needs_token_budget

        for arch in (
            "InternS2PreviewForConditionalGeneration",
            "MellumForCausalLM",
            "Qwen3MoeForCausalLM",
            "DeepseekV4ForCausalLM",
        ):
            self.assertTrue(mega_moe_needs_token_budget(arch, {}, None), arch)
        # MXFP4 DeepSeek-family models keep their runtime fallback.
        self.assertFalse(mega_moe_needs_token_budget("DeepseekV3ForCausalLM", {}, None))
        # NVFP4 experts are repacked at load: every model is checked.
        self.assertTrue(
            mega_moe_needs_token_budget(
                "DeepseekV3ForCausalLM", {"quant_algo": "NVFP4"}, None
            )
        )
        self.assertTrue(
            mega_moe_needs_token_budget("DeepseekV3ForCausalLM", {}, "modelopt_fp4")
        )

    def test_megamoe_decode_tokens_per_rank_follows_graph_bs_and_draft_tokens(self):
        # cuda_graph_config only exists on a GPU host; use a stand-in view.
        from sglang.srt.arg_groups.mega_moe_hook import mega_moe_decode_tokens_per_rank

        def view(max_bs, algorithm=None, draft_tokens=None, cg=True):
            return SimpleNamespace(
                cuda_graph_config=(
                    SimpleNamespace(decode=SimpleNamespace(max_bs=max_bs))
                    if cg
                    else None
                ),
                speculative_algorithm=algorithm,
                speculative_num_draft_tokens=draft_tokens,
                max_running_requests=None,
            )

        self.assertEqual(mega_moe_decode_tokens_per_rank(view(16384)), 16384)
        self.assertEqual(mega_moe_decode_tokens_per_rank(view(256, "EAGLE", 4)), 1024)
        # Draft tokens only count under a speculative algorithm.
        self.assertEqual(mega_moe_decode_tokens_per_rank(view(256, None, 4)), 256)
        self.assertEqual(mega_moe_decode_tokens_per_rank(view(None)), 0)
        self.assertEqual(mega_moe_decode_tokens_per_rank(view(0, cg=False)), 0)

    def test_megamoe_decode_budget_clamps_to_request_pool(self):
        """A DP16 pool of 256 requests per rank was validated as 4096 graph requests."""
        from sglang.srt.arg_groups.mega_moe_hook import (
            mega_moe_decode_tokens_per_rank,
            validate_mega_moe_token_budget,
        )

        def view(tp_size, dp_size, requests, graph_bs):
            return SimpleNamespace(
                cuda_graph_config=SimpleNamespace(
                    decode=SimpleNamespace(max_bs=graph_bs),
                    prefill=None,
                ),
                max_running_requests=requests,
                max_total_tokens=None,
                max_mamba_cache_size=None,
                enable_unified_memory=False,
                disable_radix_cache=False,
                attn_dp_size=dp_size,
                attn_cp_size=1,
                tp_size=tp_size,
                disable_attn_tp_gather=False,
                enable_prefill_cp=False,
                speculative_algorithm="DSPARK",
                speculative_num_draft_tokens=6,
                moe_a2a_backend="megamoe",
                moe_runner_backend="auto",
                disaggregation_mode="decode",
            )

        # A Hopper MXFP4 worker can verify 64 requests eagerly even when its
        # largest graph captures only 32. Each request contributes six rows.
        with (
            override_platform(is_hip=False, is_sm90=True),
            patch(
                "sglang.srt.arg_groups.mega_moe_hook.resolving_view",
                return_value=view(8, 8, 512, 32),
            ),
            envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(256),
        ):
            validate_mega_moe_token_budget(
                None, "DeepseekV4ForCausalLM", has_state_cache=False
            )
            with self.assertRaisesRegex(ValueError, "384"):
                validate_mega_moe_token_budget(
                    None,
                    "DeepseekV4ForCausalLM",
                    has_state_cache=False,
                    sm90_mxfp4=True,
                )

        self.assertEqual(
            mega_moe_decode_tokens_per_rank(view(16, 16, 4096, 4096)), 1536
        )
        self.assertEqual(mega_moe_decode_tokens_per_rank(view(16, 16, 4096, 128)), 768)
        # The pool is padded to attn TP after the DP divide: 1 -> 8, 36 // 4 = 9 -> 12.
        self.assertEqual(mega_moe_decode_tokens_per_rank(view(8, 1, 1, 4096)), 48)
        self.assertEqual(mega_moe_decode_tokens_per_rank(view(16, 4, 36, 4096)), 72)

        with (
            override_platform(is_hip=False),
            patch(
                "sglang.srt.arg_groups.mega_moe_hook.resolving_view",
                return_value=view(16, 16, 4096, 4096),
            ),
        ):
            with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(
                1536
            ):
                validate_mega_moe_token_budget(
                    None, "DeepseekV4ForCausalLM", has_state_cache=False
                )
            with (
                envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(
                    1535
                ),
                self.assertRaisesRegex(ValueError, "largest decode / verify"),
            ):
                validate_mega_moe_token_budget(
                    None, "DeepseekV4ForCausalLM", has_state_cache=False
                )

    def test_w4a4_mxfp4_megamoe_disabled_preserves_deepgemm_env(self):
        deepgemm_env = {
            "DG_USE_FP4_ACTS": "0",
            "DG_USE_MXF4_KIND": "0",
        }
        with patch.dict(os.environ, deepgemm_env, clear=False):
            args = prepare_server_args(["--model-path", "dummy"])
            # Resolve, or the check that the environment stays untouched has
            # nothing to be untouched by.
            args.resolve_once()

            self.assertFalse(resolution_result(args, "enable_w4a4_mxfp4_megamoe"))
            self.assertEqual(os.environ["DG_USE_FP4_ACTS"], "0")
            self.assertEqual(os.environ["DG_USE_MXF4_KIND"], "0")

    def test_prefill_decode_interval(self):
        args = ServerArgs(model_path="dummy", prefill_decode_interval=16)
        args.resolve_once()
        self.assertEqual(resolution_result(args, "prefill_decode_interval"), 16)

        with self.assertRaisesRegex(
            ValueError, "--prefill-decode-interval must be non-negative"
        ):
            ServerArgs(model_path="dummy", prefill_decode_interval=-1).resolve_once()

        with self.assertRaisesRegex(
            ValueError,
            "--prefill-decode-interval-min-bs must be non-negative",
        ):
            ServerArgs(
                model_path="dummy", prefill_decode_interval_min_bs=-1
            ).resolve_once()

    def test_sampling_mask_max_tokens(self):
        self.assertEqual(ServerArgs(model_path="dummy").sampling_mask_max_tokens, 4096)
        self.assertEqual(
            ServerArgs(
                model_path="dummy", sampling_mask_max_tokens=8192
            ).sampling_mask_max_tokens,
            8192,
        )
        with self.assertRaisesRegex(
            ValueError, "--sampling-mask-max-tokens must be positive"
        ):
            prepare_server_args(
                ["--model-path", "dummy", "--sampling-mask-max-tokens", "0"]
            ).resolve_once()

    def test_removed_options_name_their_replacement(self):
        """An environment variable that no longer works stops startup with a
        message naming what to use instead; so does a legacy `SGL_` prefix of a
        registered `SGLANG_` variable, and a removed choice value passed through
        the Python API (the CLI rejects it while parsing)."""
        cases = [
            (
                {"SGLANG_ENABLE_CP_V2": "1"},
                {},
                "Environment variable SGLANG_ENABLE_CP_V2 was removed in SGLang "
                f"1.0; {REMOVED_ENVS['SGLANG_ENABLE_CP_V2']}.",
            ),
            (
                {"SGL_MM_RS_THREADS": "1"},
                {},
                "Environment variable SGL_MM_RS_THREADS was removed in SGLang "
                "1.0; use SGLANG_MM_RS_THREADS.",
            ),
            (
                {},
                {"attention_backend": "nsa"},
                "--attention-backend: nsa was removed in SGLang 1.0; use dsa.",
            ),
        ]
        for env, fields, message in cases:
            with (
                self.subTest(env=env, fields=fields),
                patch.dict(os.environ, env),
                self.assertRaises(ValueError) as raised,
            ):
                ServerArgs(model_path="dummy", **fields).resolve_once()
            self.assertEqual(str(raised.exception), message)

    def test_malformed_env_value_stops_startup(self):
        """A registered environment variable whose value does not parse stops
        startup, even when only a later code path would read it."""
        with (
            envs.SGLANG_EXA_NUM_RESULTS.override("ten"),
            self.assertRaisesRegex(
                ValueError,
                'Invalid value for SGLANG_EXA_NUM_RESULTS: "ten" is not a valid '
                "integer value",
            ),
        ):
            ServerArgs(model_path="dummy").resolve_once()

    def test_dsv4_prefill_backend_cli_choices(self):
        parser = server_args_module.argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)

        base_args = ["--model-path", "dummy-model"]

        default_args = parser.parse_args(base_args)
        self.assertEqual(default_args.dsv4_prefill_backend, "auto")

        q8_args = parser.parse_args(
            base_args + ["--dsv4-prefill-backend", "flashmla_sparse_q8"]
        )
        self.assertEqual(q8_args.dsv4_prefill_backend, "flashmla_sparse_q8")

        cutedsl_args = parser.parse_args(
            base_args + ["--dsv4-prefill-backend", "cutedsl_h16"]
        )
        self.assertEqual(cutedsl_args.dsv4_prefill_backend, "cutedsl_h16")

        with self.assertRaises(SystemExit):
            parser.parse_args(base_args + ["--dsv4-prefill-backend", "flashmla_kv"])

    def test_return_hidden_states_mode_configuration(self):
        def _resolved(**kwargs):
            server_args = ServerArgs(**kwargs)
            server_args.resolve_once()
            return server_args

        disabled = _resolved(model_path="dummy")
        self.assertFalse(resolution_result(disabled, "enable_return_hidden_states"))
        self.assertIsNone(resolution_result(disabled, "return_hidden_states_mode"))

        last = _resolved(
            model_path="dummy",
            return_hidden_states_mode="last",
        )
        self.assertTrue(resolution_result(last, "enable_return_hidden_states"))
        self.assertEqual(resolution_result(last, "return_hidden_states_mode"), "last")

        legacy_full = _resolved(
            model_path="dummy",
            enable_return_hidden_states=True,
        )
        self.assertTrue(resolution_result(legacy_full, "enable_return_hidden_states"))
        self.assertEqual(
            resolution_result(legacy_full, "return_hidden_states_mode"), "full"
        )

        parsed_last = prepare_server_args(
            [
                "--model-path",
                "dummy",
                "--return-hidden-states-mode",
                "last",
            ]
        )
        parsed_last.resolve_once()
        self.assertTrue(resolution_result(parsed_last, "enable_return_hidden_states"))
        self.assertEqual(
            resolution_result(parsed_last, "return_hidden_states_mode"), "last"
        )

        # The rejection is resolution's, not the constructor's.
        with self.assertRaisesRegex(
            ValueError,
            "return_hidden_states_mode must be one of",
        ):
            _resolved(
                model_path="dummy",
                return_hidden_states_mode="lst",
            )

    def test_draft_quantization_explicitness_survives_asdict_round_trip(self):
        inherited = ServerArgs(model_path="dummy", quantization="modelopt_fp4")
        handle_missing_default_values(inherited)
        self.assertEqual(
            resolution_result(inherited, "speculative_draft_model_quantization"),
            "modelopt_fp4",
        )
        # The provenance bit, not the public field: `from_server_args` reads
        # `cfg._speculative_draft_quantization_explicitly_set` to tell an
        # inherited draft quantization from one the operator asked for, and
        # resolution decided the value without consuming that evidence.
        self.assertFalse(
            resolution_result(
                inherited, "_speculative_draft_quantization_explicitly_set"
            )
        )

        # And across the hop that matters: the scheduler and the draft worker
        # rebuild the record from its fields and resolve again, so the bit has
        # to survive `asdict` and come back the same the second time.
        reconstructed = ServerArgs(**msgspec.structs.asdict(inherited))
        handle_missing_default_values(reconstructed)

        self.assertFalse(
            resolution_result(
                reconstructed, "_speculative_draft_quantization_explicitly_set"
            )
        )

    def test_moe_runner_backend_explicitness_ignores_resolved_defaults(self):
        # NVFP4 MoE layers refuse what FlashInfer CUTLASS cannot run yet only
        # when the user did not pick it, so the modelopt_fp4 default on SM120,
        # declared over auto by the MoE hook, must not count as a choice.
        def resolve(**kwargs):
            args = ServerArgs(model_path="dummy", **kwargs)
            handle_missing_default_values(args)
            handle_moe_kernel_config(args)
            return args

        with override_platform(is_sm120=True):
            for kwargs, backend, explicit in (
                (dict(quantization="modelopt_fp4"), "flashinfer_cutlass", False),
                (
                    dict(
                        quantization="modelopt_fp4",
                        moe_runner_backend="flashinfer_cutlass",
                    ),
                    "flashinfer_cutlass",
                    True,
                ),
                ({}, "auto", False),
            ):
                with self.subTest(**kwargs):
                    args = resolve(**kwargs)
                    self.assertEqual(
                        resolution_result(args, "moe_runner_backend"), backend
                    )
                    self.assertIs(
                        resolution_result(args, "_moe_runner_backend_explicitly_set"),
                        explicit,
                    )

            # A child process rebuilds the record from the published fields,
            # which carry the resolved backend, and resolves it again.
            published = resolve(quantization="modelopt_fp4")
            rebuilt = resolve(
                quantization="modelopt_fp4",
                moe_runner_backend=resolution_result(published, "moe_runner_backend"),
                _moe_runner_backend_explicitly_set=resolution_result(
                    published, "_moe_runner_backend_explicitly_set"
                ),
            )
            self.assertIs(
                resolution_result(rebuilt, "_moe_runner_backend_explicitly_set"),
                False,
            )

    def test_draft_moe_runner_backend_explicitness(self):
        # The draft's NVFP4 MoE layers take their own answer from the draft's
        # resolved MoE choices: a draft backend the user passed is
        # explicit, an unset one inherits the target's only when it keeps the
        # target's backend.
        def resolve(**kwargs):
            args = ServerArgs(model_path="dummy", **kwargs)
            handle_missing_default_values(args)
            handle_moe_kernel_config(args)
            handle_speculative_decoding(args)
            return args

        fp4 = dict(quantization="modelopt_fp4")
        explicit_cutlass = dict(fp4, moe_runner_backend="flashinfer_cutlass")
        with override_platform(is_sm120=True):
            for kwargs, draft_backend, explicit in (
                (explicit_cutlass, "flashinfer_cutlass", True),
                (
                    dict(explicit_cutlass, speculative_moe_runner_backend="auto"),
                    "auto",
                    False,
                ),
                (
                    dict(fp4, speculative_moe_runner_backend="flashinfer_cutlass"),
                    "flashinfer_cutlass",
                    True,
                ),
                (fp4, "flashinfer_cutlass", False),
                (dict(moe_runner_backend="lora_marlin"), "auto", False),
            ):
                with self.subTest(**kwargs):
                    args = resolve(**kwargs)
                    self.assertEqual(
                        resolution_result(args, "speculative_moe_runner_backend"),
                        draft_backend,
                    )
                    self.assertIs(
                        resolution_result(
                            args, "_speculative_moe_runner_backend_explicitly_set"
                        ),
                        explicit,
                    )

            # A child process rebuilds the record from the published fields,
            # where the draft backend is no longer unset, and resolves again.
            published = resolve(**fp4)
            rebuilt = resolve(
                **fp4,
                **{
                    name: resolution_result(published, name)
                    for name in (
                        "moe_runner_backend",
                        "_moe_runner_backend_explicitly_set",
                        "speculative_moe_runner_backend",
                        "_speculative_moe_runner_backend_explicitly_set",
                    )
                },
            )
            self.assertIs(
                resolution_result(
                    rebuilt, "_speculative_moe_runner_backend_explicitly_set"
                ),
                False,
            )

    def test_config_nested_dict_args_are_json(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write("mm-process-config:\n  image:\n    resize: 128\n")
            config_file = f.name

        try:
            parser = server_args_module.argparse.ArgumentParser()
            ServerArgs.add_cli_args(parser)
            merged = ConfigArgumentMerger(parser).merge_config_with_args(
                [
                    "--config",
                    config_file,
                    "--model-path",
                    DEFAULT_SMALL_MODEL_NAME_FOR_TEST_QWEN,
                ]
            )
            value = merged[merged.index("--mm-process-config") + 1]
            parsed = parser.parse_args(merged)

            self.assertEqual(json.loads(value), {"image": {"resize": 128}})
            self.assertEqual(parsed.mm_process_config, {"image": {"resize": 128}})
        finally:
            os.unlink(config_file)


class TestWatermarkServerArgs(CustomTestCase):
    def test_unknown_algorithm_refused_with_watermarking_off(self):
        with self.assertRaisesRegex(ValueError, "unknown --watermark-algorithm"):
            validation_hook.check_watermark_server_args(
                ServerArgs(model_path="dummy", watermark_algorithm="kirchenbauer")
            )

    def test_every_algorithm_choice_has_an_adapter(self):
        from sglang.srt.sampling.watermarking import runtime

        self.assertEqual(sorted(runtime._ADAPTERS), sorted(WATERMARK_ALGORITHM_CHOICES))


class TestMmEncoderDataParallelLogging(CustomTestCase):
    def test_logs_when_encoder_dp_has_no_parallelism(self):
        server_args = ServerArgs(
            model_path="dummy", mm_enable_dp_encoder=True, tp_size=1
        )

        with self.assertLogs(parallel_hook.logger, level="WARNING") as logs:
            handle_data_parallelism(server_args)

        self.assertIn("TP=1", logs.output[0])
        self.assertIn("no data-parallel work", logs.output[0])

    def test_logs_encoder_dp_tradeoff_for_tp(self):
        server_args = ServerArgs(
            model_path="dummy", mm_enable_dp_encoder=True, tp_size=4
        )

        with self.assertLogs(parallel_hook.logger, level="INFO") as logs:
            handle_data_parallelism(server_args)

        self.assertIn("TP=4", logs.output[0])
        self.assertIn("high-resolution or multi-image", logs.output[0])


class TestAdminApiKeyEnv(CustomTestCase):
    def test_env_fills_a_missing_flag(self):
        server_args = ServerArgs(model_path="dummy")

        with envs.SGLANG_ADMIN_API_KEY.override("sk-env"):
            handle_admin_api_key_env(server_args)

        self.assertEqual(resolution_result(server_args, "admin_api_key"), "sk-env")

    def test_flag_wins_over_env(self):
        server_args = ServerArgs(model_path="dummy", admin_api_key="sk-flag")

        with envs.SGLANG_ADMIN_API_KEY.override("sk-env"):
            handle_admin_api_key_env(server_args)

        self.assertEqual(resolution_result(server_args, "admin_api_key"), "sk-flag")


class TestTokenSpaceProcessorArgs(CustomTestCase):
    def test_rejects_encoder_disaggregation(self):
        for role in ("encoder_only", "language_only"):
            with self.subTest(role=role):
                server_args = ServerArgs(
                    model_path="dummy",
                    enable_token_space_processor=True,
                    **{role: True},
                )

                with self.assertRaisesRegex(ValueError, "encoder disaggregation"):
                    pd_disaggregation_hook.handle_encoder_disaggregation(server_args)


class TestLanguageModelOnlyArchitectures(CustomTestCase):
    @staticmethod
    def _handle(architecture):
        from sglang.srt.arg_groups.model_hook import handle_language_model_only

        server_args = ServerArgs(model_path="dummy", language_model_only=True)
        server_args._model_config = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=[architecture])
        )
        handle_language_model_only(server_args)

    def test_accepts_qwen4_exp(self):
        self._handle("Qwen4ExpForConditionalGeneration")

    def test_rejects_an_unlisted_architecture(self):
        with self.assertRaisesRegex(ValueError, "does not support"):
            self._handle("LlamaForCausalLM")


class TestMultimodalFeatureTransport(CustomTestCase):
    @staticmethod
    def _set_model_type(server_args, *, is_multimodal):
        server_args._model_config = SimpleNamespace(is_multimodal=is_multimodal)

    @override_platform(is_cuda=True)
    def test_cuda_ipc_is_explicit_and_bounded(self):
        server_args = ServerArgs(
            model_path="dummy",
            mm_feature_transport="cuda_ipc",
            tokenizer_worker_num=4,
            base_gpu_id=2,
        )

        with self.assertLogs(serving_hook.logger, level="INFO") as logs:
            handle_multimodal_feature_transport(server_args)

        self.assertEqual(
            resolution_result(server_args, "mm_feature_transport"), "cuda_ipc"
        )

        output = "\n".join(logs.output)
        self.assertIn("base GPU 2", output)
        self.assertIn("4 tokenizer worker", output)

    @override_platform(is_cuda=True)
    def test_cuda_ipc_rejects_multi_node(self):
        """CUDA IPC handles are node-local, so an explicit cuda_ipc on a
        multi-node layout must be refused at resolution rather than boot a
        server whose second node can never open the pool."""
        server_args = ServerArgs(
            model_path="dummy", mm_feature_transport="cuda_ipc", nnodes=2
        )

        with self.assertRaisesRegex(ValueError, "cuda_ipc only supports a single node"):
            handle_multimodal_feature_transport(server_args)

    @override_platform(is_cuda=True)
    def test_default_transport_is_cpu_for_text_only_model(self):
        server_args = ServerArgs(model_path="dummy")
        self._set_model_type(server_args, is_multimodal=False)

        with self.assertNoLogs(server_args_module.logger, level="INFO"):
            handle_multimodal_feature_transport(server_args)

        self.assertEqual(resolution_result(server_args, "mm_feature_transport"), "cpu")

    @override_platform(is_cuda=True)
    def test_default_transport_is_cpu_for_multimodal_model(self):
        server_args = ServerArgs(model_path="dummy")
        self._set_model_type(server_args, is_multimodal=True)

        with self.assertNoLogs(server_args_module.logger, level="INFO"):
            handle_multimodal_feature_transport(server_args)

        self.assertEqual(resolution_result(server_args, "mm_feature_transport"), "cpu")

    @patch("sglang.srt.arg_groups.serving_hook.os.path.exists", return_value=True)
    @patch(
        "sglang.srt.arg_groups.serving_hook.is_mnnvl_fabric_device", return_value=True
    )
    @override_platform(is_cuda=True)
    @patch(
        "sglang.srt.model_loader.utils.supports_cuda_vmm_feature_transport",
        return_value=True,
    )
    def test_default_transport_is_cuda_vmm_for_supported_multinode_mnnvl(
        self, _mock_supports_cuda_vmm, _mock_is_cuda, _mock_is_mnnvl
    ):
        server_args = ServerArgs(model_path="dummy", nnodes=2)
        self._set_model_type(server_args, is_multimodal=True)

        with self.assertLogs(serving_hook.logger, level="INFO") as logs:
            handle_multimodal_feature_transport(server_args)

        self.assertEqual(
            resolution_result(server_args, "mm_feature_transport"), "cuda_vmm"
        )

        output = "\n".join(logs.output)
        self.assertIn("auto-resolved to cuda_vmm", output)
        self.assertIn("CUDA FABRIC", output)

    @patch("sglang.srt.arg_groups.serving_hook.os.path.exists", return_value=True)
    @patch(
        "sglang.srt.arg_groups.serving_hook.is_mnnvl_fabric_device", return_value=True
    )
    @override_platform(is_cuda=True)
    @patch(
        "sglang.srt.model_loader.utils.supports_cuda_vmm_feature_transport",
        return_value=False,
    )
    def test_default_transport_is_cpu_for_unsupported_multinode_model(
        self, _mock_supports_cuda_vmm, _mock_is_cuda, _mock_is_mnnvl
    ):
        server_args = ServerArgs(model_path="dummy", nnodes=2)
        self._set_model_type(server_args, is_multimodal=True)

        with self.assertLogs(serving_hook.logger, level="INFO") as logs:
            handle_multimodal_feature_transport(server_args)

        self.assertEqual(resolution_result(server_args, "mm_feature_transport"), "cpu")

        self.assertIn("has not opted into CUDA VMM", "\n".join(logs.output))

    @patch("sglang.srt.arg_groups.serving_hook.os.path.exists", return_value=False)
    @patch(
        "sglang.srt.arg_groups.serving_hook.is_mnnvl_fabric_device", return_value=True
    )
    @override_platform(is_cuda=True)
    def test_default_transport_is_cpu_without_imex_channel(
        self, _mock_is_cuda, _mock_is_mnnvl
    ):
        server_args = ServerArgs(model_path="dummy", nnodes=2)
        self._set_model_type(server_args, is_multimodal=True)

        with self.assertLogs(serving_hook.logger, level="INFO") as logs:
            handle_multimodal_feature_transport(server_args)

        self.assertEqual(resolution_result(server_args, "mm_feature_transport"), "cpu")

        self.assertIn("no IMEX channel", "\n".join(logs.output))

    @patch(
        "sglang.srt.arg_groups.serving_hook.is_mnnvl_fabric_device", return_value=False
    )
    @override_platform(is_cuda=True)
    def test_default_transport_is_cpu_for_multinode_non_mnnvl(self, _mock_is_cuda):
        server_args = ServerArgs(model_path="dummy", nnodes=2)
        self._set_model_type(server_args, is_multimodal=True)

        handle_multimodal_feature_transport(server_args)

        self.assertEqual(resolution_result(server_args, "mm_feature_transport"), "cpu")

    @override_platform(is_cuda=True)
    def test_default_transport_is_cpu_for_language_only_model(self):
        server_args = ServerArgs(model_path="dummy", language_only=True)
        self._set_model_type(server_args, is_multimodal=True)

        handle_multimodal_feature_transport(server_args)

        self.assertEqual(resolution_result(server_args, "mm_feature_transport"), "cpu")

    @override_platform(is_cuda=False)
    def test_cuda_ipc_rejects_non_nvidia_platforms(self):
        server_args = ServerArgs(model_path="dummy", mm_feature_transport="cuda_ipc")

        with self.assertRaisesRegex(ValueError, "requires NVIDIA CUDA"):
            handle_multimodal_feature_transport(server_args)

    @override_platform(is_cuda=True)
    def test_cuda_vmm_is_explicit_and_uses_shared_budget(self):
        server_args = ServerArgs(
            model_path="dummy",
            mm_feature_transport="cuda_vmm",
            nnodes=2,
            tokenizer_worker_num=2,
        )

        with envs.SGLANG_MM_FEATURE_CACHE_MB.override(256):
            with self.assertLogs(serving_hook.logger, level="INFO") as logs:
                handle_multimodal_feature_transport(server_args)

            self.assertEqual(
                resolution_result(server_args, "mm_feature_transport"), "cuda_vmm"
            )

        output = "\n".join(logs.output)
        self.assertIn("CUDA FABRIC", output)
        self.assertIn("256 MiB", output)
        self.assertIn("2 tokenizer worker", output)
        self.assertIn("falls back to inline CPU", output)

    @override_platform(is_cuda=False)
    def test_cuda_vmm_rejects_non_nvidia_platforms(self):
        server_args = ServerArgs(model_path="dummy", mm_feature_transport="cuda_vmm")

        with self.assertRaisesRegex(ValueError, "requires NVIDIA CUDA"):
            handle_multimodal_feature_transport(server_args)

    @override_platform(is_cuda=True)
    def test_cuda_vmm_allows_rust_server(self):
        server_args = ServerArgs(model_path="dummy", mm_feature_transport="cuda_vmm")

        with (
            patch.dict(os.environ, {}, clear=False),
            envs.SGLANG_RUST_SERVER.override(True),
        ):
            handle_multimodal_feature_transport(server_args)

        self.assertEqual(
            resolution_result(server_args, "mm_feature_transport"), "cuda_vmm"
        )

    @override_platform(is_cuda=True)
    def test_cuda_vmm_rejects_pipeline_parallelism(self):
        server_args = ServerArgs(
            model_path="dummy", mm_feature_transport="cuda_vmm", pp_size=2
        )

        with self.assertRaisesRegex(ValueError, "pipeline parallelism"):
            handle_multimodal_feature_transport(server_args)


class TestMambaCacheStochasticRounding(unittest.TestCase):
    def test_rejects_fp32_ssm_cache(self):
        server_args = ServerArgs(
            model_path="dummy",
            mamba_ssm_dtype="float32",
            enable_mamba_cache_stochastic_rounding=True,
        )

        with self.assertRaisesRegex(ValueError, "--mamba-ssm-dtype float16"):
            handle_mamba_backend(server_args)

    @override_platform(is_cuda=False)
    def test_rejects_non_cuda(self):
        server_args = ServerArgs(
            model_path="dummy",
            mamba_ssm_dtype="float16",
            enable_mamba_cache_stochastic_rounding=True,
        )

        with self.assertRaisesRegex(ValueError, "NVIDIA CUDA"):
            handle_mamba_backend(server_args)

    @override_platform(is_cuda=True)
    @override_platform(is_sm100=False)
    def test_rejects_triton_without_sm100(self):
        server_args = ServerArgs(
            model_path="dummy",
            mamba_ssm_dtype="float16",
            mamba_backend="triton",
            enable_mamba_cache_stochastic_rounding=True,
        )

        with self.assertRaisesRegex(ValueError, "requires SM100"):
            handle_mamba_backend(server_args)


class TestInt8MambaCheckpointCompatibility(unittest.TestCase):
    def test_rejects_unified_memory(self):
        """The unified pool has no int8 checkpoint pool; the flag used to be
        accepted and then silently ignored."""
        server_args = ServerArgs(
            model_path="dummy",
            enable_int8_mamba_checkpoint=True,
            enable_unified_memory=True,
        )

        with self.assertRaisesRegex(ValueError, "--enable-unified-memory"):
            handle_int8_mamba_checkpoint(server_args)

    def test_unified_memory_alone_is_accepted(self):
        """An inverted condition here would reject every unified launch."""
        handle_int8_mamba_checkpoint(
            ServerArgs(model_path="dummy", enable_unified_memory=True)
        )


class TestKV4Compatibility(unittest.TestCase):
    def setUp(self):
        self._use_mla_backend_patcher = patch(
            "sglang.srt.arg_groups.kv_cache_hook.use_mla_backend",
            return_value=False,
        )
        self._use_mla_backend_patcher.start()
        self.addCleanup(self._use_mla_backend_patcher.stop)

    @staticmethod
    def _make_nvfp4_args(**overrides):
        return ServerArgs(
            model_path="dummy",
            kv_cache_dtype="nvfp4",
            attention_backend="trtllm_mha",
            **overrides,
        )

    @staticmethod
    def _make_unrouted_nvfp4_args(**overrides):
        return ServerArgs(model_path="dummy", kv_cache_dtype="nvfp4", **overrides)

    @override_platform(is_cuda=True, is_sm100=True, is_sm120=False)
    def test_prefill_kv_dequant_dtype_selects_native_backends_on_sm100(self):
        args = self._make_unrouted_nvfp4_args(prefill_kv_cache_dequant_dtype="nvfp4")
        handle_nvfp4_prefill_kv_dequant_dtype(args)
        self.assertEqual(
            resolution_result(args, "prefill_attention_backend"), "trtllm_mha"
        )
        self.assertEqual(
            resolution_result(args, "decode_attention_backend"), "trtllm_mha"
        )

    @override_platform(is_cuda=True, is_sm100=True, is_sm120=False)
    def test_prefill_kv_dequant_dtype_selects_fp8_prefill_on_sm100(self):
        args = self._make_unrouted_nvfp4_args(prefill_kv_cache_dequant_dtype="fp8_e4m3")
        handle_nvfp4_prefill_kv_dequant_dtype(args)
        self.assertEqual(
            resolution_result(args, "prefill_attention_backend"), "flashinfer"
        )
        self.assertEqual(
            resolution_result(args, "decode_attention_backend"), "trtllm_mha"
        )

    @override_platform(is_cuda=True, is_sm100=True, is_sm120=False)
    def test_prefill_kv_dequant_dtype_auto_defaults_to_native_on_sm100(self):
        args = self._make_unrouted_nvfp4_args()
        handle_nvfp4_prefill_kv_dequant_dtype(args)
        self.assertEqual(
            resolution_result(args, "prefill_kv_cache_dequant_dtype"), "nvfp4"
        )
        self.assertEqual(
            resolution_result(args, "prefill_attention_backend"), "trtllm_mha"
        )

    @override_platform(is_cuda=True, is_sm100=True, is_sm120=False)
    def test_prefill_kv_dequant_dtype_auto_preserves_fp8_prefill_recipe(self):
        args = self._make_unrouted_nvfp4_args(
            prefill_attention_backend="flashinfer",
            decode_attention_backend="trtllm_mha",
        )
        handle_nvfp4_prefill_kv_dequant_dtype(args)
        self.assertEqual(
            resolution_result(args, "prefill_kv_cache_dequant_dtype"), "fp8_e4m3"
        )

    @override_platform(is_cuda=True, is_sm100=False, is_sm120=True)
    def test_prefill_kv_dequant_dtype_auto_defaults_to_fp8_on_sm120(self):
        args = self._make_unrouted_nvfp4_args()
        handle_nvfp4_prefill_kv_dequant_dtype(args)
        self.assertEqual(
            resolution_result(args, "prefill_kv_cache_dequant_dtype"), "fp8_e4m3"
        )
        self.assertEqual(
            resolution_result(args, "prefill_attention_backend"), "flashinfer"
        )

    @override_platform(is_cuda=True, is_sm100=False, is_sm120=True)
    def test_prefill_kv_dequant_dtype_rejects_native_prefill_off_sm100(self):
        args = self._make_unrouted_nvfp4_args(prefill_kv_cache_dequant_dtype="nvfp4")
        with self.assertRaisesRegex(ValueError, "requires SM100"):
            handle_nvfp4_prefill_kv_dequant_dtype(args)

    @override_platform(is_cuda=True, is_sm100=True, is_sm120=False)
    def test_prefill_kv_dequant_dtype_rejects_conflicting_prefill_backend(self):
        args = self._make_unrouted_nvfp4_args(
            prefill_kv_cache_dequant_dtype="nvfp4",
            prefill_attention_backend="flashinfer",
        )
        with self.assertRaisesRegex(ValueError, "Remove the backend option"):
            handle_nvfp4_prefill_kv_dequant_dtype(args)

    @override_platform(is_cuda=True, is_sm100=True, is_sm120=False)
    def test_prefill_kv_dequant_dtype_rejects_conflicting_decode_backend(self):
        args = self._make_unrouted_nvfp4_args(
            prefill_kv_cache_dequant_dtype="fp8_e4m3",
            decode_attention_backend="flashinfer",
        )
        with self.assertRaisesRegex(ValueError, "NVFP4 decode requires"):
            handle_nvfp4_prefill_kv_dequant_dtype(args)

    @override_platform(is_cuda=True, is_sm100=True, is_sm120=False)
    def test_prefill_kv_dequant_dtype_rejects_deterministic_inference(self):
        """NVFP4 decode is trtllm_mha only; this resolver runs after the
        deterministic backend check, so it must not switch decode silently."""
        args = self._make_unrouted_nvfp4_args(
            enable_deterministic_inference=True, attention_backend="flashinfer"
        )
        with self.assertRaisesRegex(ValueError, "deterministic inference"):
            handle_nvfp4_prefill_kv_dequant_dtype(args)

    @override_platform(is_cuda=True, is_sm100=True, is_sm120=False)
    def test_prefill_kv_dequant_dtype_rejects_non_nvfp4_storage(self):
        args = ServerArgs(
            model_path="dummy",
            kv_cache_dtype="fp8_e4m3",
            prefill_kv_cache_dequant_dtype="nvfp4",
        )
        with self.assertRaisesRegex(ValueError, "applies only"):
            handle_nvfp4_prefill_kv_dequant_dtype(args)

    @override_platform(is_cuda=True, is_sm100=True, is_sm120=False)
    def test_sm100_native_nvfp4_allows_topk_one_speculative_decoding(self):
        for algorithm in ("EAGLE", "EAGLE3", "NEXTN"):
            for prefill_backend, decode_backend in (
                (None, None),
                ("flashinfer", "trtllm_mha"),
            ):
                for speculative_attention_mode in ("prefill", "decode"):
                    with self.subTest(
                        algorithm=algorithm,
                        prefill_backend=prefill_backend,
                        decode_backend=decode_backend,
                        speculative_attention_mode=speculative_attention_mode,
                    ):
                        args = self._make_nvfp4_args(
                            prefill_attention_backend=prefill_backend,
                            decode_attention_backend=decode_backend,
                            speculative_algorithm=algorithm,
                            speculative_eagle_topk=1,
                            speculative_attention_mode=speculative_attention_mode,
                        )
                        handle_kv4_compatibility(args)
                        expected_mode = (
                            "decode"
                            if prefill_backend == "flashinfer"
                            and speculative_attention_mode == "prefill"
                            else speculative_attention_mode
                        )
                        self.assertEqual(
                            resolution_result(args, "speculative_attention_mode"),
                            expected_mode,
                        )
                        self.assertEqual(
                            resolution_result(
                                args, "speculative_draft_attention_backend"
                            ),
                            "trtllm_mha",
                        )

    @override_platform(is_cuda=True, is_sm100=True, is_sm120=False)
    def test_sm100_native_nvfp4_rejects_unvalidated_spec_algorithms(self):
        for algorithm in ("STANDALONE", "FROZEN_KV_MTP", "CUSTOM_SPEC"):
            with self.subTest(algorithm=algorithm):
                args = self._make_nvfp4_args(speculative_algorithm=algorithm)
                with self.assertRaisesRegex(ValueError, "supports EAGLE"):
                    handle_kv4_compatibility(args)

    @override_platform(is_cuda=True, is_sm100=True, is_sm120=False)
    def test_sm100_native_nvfp4_rejects_non_native_draft_backend(self):
        args = self._make_nvfp4_args(
            speculative_algorithm="EAGLE",
            speculative_eagle_topk=1,
            speculative_draft_attention_backend="flashinfer",
        )
        with self.assertRaisesRegex(ValueError, "physical NVFP4 KV layout"):
            handle_kv4_compatibility(args)

    @override_platform(is_cuda=True, is_sm100=True, is_sm120=False)
    def test_sm100_native_nvfp4_ngram_needs_no_draft_backend(self):
        args = self._make_nvfp4_args(
            speculative_algorithm="NGRAM",
            speculative_ngram_max_bfs_breadth=1,
        )
        handle_kv4_compatibility(args)
        self.assertIsNone(
            resolution_result(args, "speculative_draft_attention_backend")
        )

    @override_platform(is_cuda=True, is_sm100=True, is_sm120=False)
    def test_sm100_native_nvfp4_rejects_branched_ngram(self):
        args = self._make_nvfp4_args(
            speculative_algorithm="NGRAM",
            speculative_ngram_max_bfs_breadth=2,
        )
        with self.assertRaisesRegex(ValueError, "speculative-ngram-max-bfs-breadth=1"):
            handle_kv4_compatibility(args)

    @override_platform(is_cuda=True, is_sm100=True, is_sm120=False)
    def test_sm100_native_nvfp4_rejects_prefix_commit_spec_algorithms(self):
        for algorithm in ("DFLASH", "DSPARK"):
            with self.subTest(algorithm=algorithm):
                args = self._make_nvfp4_args(speculative_algorithm=algorithm)
                with self.assertRaisesRegex(ValueError, algorithm):
                    handle_kv4_compatibility(args)

    @override_platform(is_cuda=True, is_sm100=False, is_sm120=True)
    def test_sm120_xqa_keeps_existing_speculative_support(self):
        args = self._make_nvfp4_args(speculative_algorithm="EAGLE")
        handle_kv4_compatibility(args)

    @override_platform(is_cuda=True, is_sm100=True, is_sm120=False)
    def test_sm100_native_nvfp4_allows_monolithic_non_speculative_inference(self):
        args = self._make_nvfp4_args()
        handle_kv4_compatibility(args)

    @override_platform(is_cuda=True, is_sm100=True, is_sm120=False)
    def test_sm100_native_nvfp4_rejects_host_tiered_cache(self):
        for option in ("enable_hierarchical_cache", "enable_lmcache"):
            with self.subTest(option=option):
                args = self._make_nvfp4_args(**{option: True})
                with self.assertRaisesRegex(ValueError, "host pools"):
                    handle_kv4_compatibility(args)

    @override_platform(is_cuda=True, is_sm100=True, is_sm120=False)
    def test_sm100_native_nvfp4_rejects_pd_disaggregation(self):
        args = self._make_nvfp4_args(disaggregation_mode="decode")
        with self.assertRaisesRegex(ValueError, "PD disaggregation"):
            handle_kv4_compatibility(args)

    @override_platform(is_cuda=True, is_sm100=True, is_sm120=False)
    def test_nvfp4_rejects_unified_memory(self):
        args = self._make_nvfp4_args(enable_unified_memory=True)
        with self.assertRaisesRegex(ValueError, "enable-unified-memory"):
            handle_kv4_compatibility(args)


_PLATFORM_KV_CACHE_DTYPE = "example_platform_kv"


def _register_platform_kv_cache_dtype(test):
    """Register a platform KV cache dtype for ``test`` only; both stores are global."""
    choices = list(KV_CACHE_DTYPE_CHOICES)
    test.addCleanup(KV_CACHE_DTYPE_CHOICES.__setitem__, slice(None), choices)
    registry = patch.dict(
        platform_kv_cache_dtype._REGISTERED_KV_CACHE_DTYPES, clear=True
    )
    registry.start()
    test.addCleanup(registry.stop)
    platform_kv_cache_dtype.register_kv_cache_dtype(_PLATFORM_KV_CACHE_DTYPE)


class TestPlatformKVCacheDtypeCompatibility(CustomTestCase):
    """A registered KV cache dtype has no in-tree implementation: only an
    out-of-tree platform that declares it may select it, and not with core's
    per-head KV layout paths."""

    def setUp(self):
        _register_platform_kv_cache_dtype(self)

    @staticmethod
    def _resolve(
        *, out_of_tree, declared, kv_cache_dtype=_PLATFORM_KV_CACHE_DTYPE, **overrides
    ):
        args = ServerArgs(
            model_path="dummy", kv_cache_dtype=kv_cache_dtype, **overrides
        )
        with patch("sglang.srt.arg_groups.kv_cache_hook.current_platform") as platform:
            platform.is_out_of_tree.return_value = out_of_tree
            platform.supports_kv_cache_dtype.side_effect = lambda dtype: (
                dtype in declared
            )
            handle_platform_kv_cache_dtype_compatibility(args)

    def test_only_an_out_of_tree_platform_declaring_the_dtype_accepts_it(self):
        name = _PLATFORM_KV_CACHE_DTYPE
        for out_of_tree, declared in ((False, {name}), (True, set())):
            with (
                self.subTest(out_of_tree=out_of_tree, declared=declared),
                self.assertRaisesRegex(ValueError, "does not declare support"),
            ):
                self._resolve(out_of_tree=out_of_tree, declared=declared)
        self._resolve(out_of_tree=True, declared={name})

    def test_built_in_dtypes_ignore_the_platform_declaration(self):
        self._resolve(out_of_tree=True, declared=set(), kv_cache_dtype="fp8_e4m3")

    def test_declared_dtype_rejects_pd_and_host_kv_pools(self):
        for flag, overrides in (
            ("--disaggregation-mode", {"disaggregation_mode": "prefill"}),
            ("--enable-hierarchical-cache", {"enable_hierarchical_cache": True}),
            ("--enable-lmcache", {"enable_lmcache": True}),
        ):
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, flag):
                self._resolve(
                    out_of_tree=True, declared={_PLATFORM_KV_CACHE_DTYPE}, **overrides
                )


class TestMxfp8KVCacheCompatibility(CustomTestCase):
    """MXFP8 KV cache: Blackwell for any model; SM90 only for Inkling 2, whose
    decode kernel is the only SM90 reader of MXFP8 pages."""

    @staticmethod
    def _resolve(*, sm, arch, **overrides):
        args = ServerArgs(model_path="dummy", kv_cache_dtype="mxfp8", **overrides)
        hf = SimpleNamespace(architectures=[arch])
        args._model_config = SimpleNamespace(hf_config=hf)
        with override_platform(
            is_cuda=True,
            device_sm=sm,
            is_sm90=sm == 90,
            is_sm120=sm == 120,
            is_blackwell=sm >= 100,
        ):
            handle_mxfp8_kv_cache_compatibility(args)

    def test_sm90_accepts_only_inkling2(self):
        for arch in (
            "Inkling2ForConditionalGeneration",
            "Inkling2LoopForConditionalGeneration",
        ):
            with self.subTest(arch=arch):
                self._resolve(sm=90, arch=arch)
        with self.assertRaisesRegex(ValueError, "only Inkling 2"):
            self._resolve(sm=90, arch="LlamaForCausalLM")

    def test_blackwell_accepts_any_model_and_older_gpus_reject(self):
        self._resolve(sm=100, arch="LlamaForCausalLM")
        with self.assertRaisesRegex(ValueError, "requires an SM90"):
            self._resolve(sm=80, arch="Inkling2ForConditionalGeneration")

    def test_bf16_copy_path_rejects_unified_memory(self):
        for sm in (90, 120):
            with (
                self.subTest(sm=sm),
                self.assertRaisesRegex(ValueError, "--enable-unified-memory"),
            ):
                self._resolve(
                    sm=sm,
                    arch="Inkling2ForConditionalGeneration",
                    enable_unified_memory=True,
                )


class TestLoraForwardDomains(unittest.TestCase):
    def test_rejects_concurrent_forwards(self):
        for runner in ("auto", "lora_cutedsl"):
            with self.subTest(runner=runner):
                args = ServerArgs(
                    model_path="dummy",
                    tp_size=2,
                    enable_lora=True,
                    lora_backend="triton_v2",
                    moe_runner_backend=runner,
                    max_lora_rank=8,
                    lora_target_modules=["down_proj"],
                    enable_two_batch_overlap=True,
                )
                with self.assertRaises(ValueError):
                    check_lora_server_args(args)


class TestLoadBalanceMethod(unittest.TestCase):
    def _load_balance_args(self, **kwargs):
        server_args = ServerArgs(model_path="dummy", **kwargs)
        handle_pd_disaggregation(server_args)
        handle_load_balance_method(server_args)
        return server_args

    def test_non_pd_defaults_to_round_robin(self):
        server_args = self._load_balance_args(disaggregation_mode="null")
        self.assertEqual(
            resolution_result(server_args, "load_balance_method"), "round_robin"
        )

    def test_pd_prefill_defaults_to_follow_bootstrap_room(self):
        server_args = self._load_balance_args(disaggregation_mode="prefill")
        self.assertEqual(
            resolution_result(server_args, "load_balance_method"),
            "follow_bootstrap_room",
        )

    def test_pd_decode_defaults_to_round_robin(self):
        server_args = self._load_balance_args(disaggregation_mode="decode")
        self.assertEqual(
            resolution_result(server_args, "load_balance_method"), "round_robin"
        )

    def test_pd_rejects_allow_auto_truncate(self):
        for mode in ("prefill", "decode"):
            with self.subTest(mode=mode):
                server_args = ServerArgs(
                    model_path="dummy",
                    disaggregation_mode=mode,
                    allow_auto_truncate=True,
                )
                with self.assertRaisesRegex(ValueError, "--allow-auto-truncate"):
                    handle_pd_disaggregation(server_args)

    def test_non_pd_keeps_allow_auto_truncate(self):
        server_args = ServerArgs(model_path="dummy", allow_auto_truncate=True)
        handle_pd_disaggregation(server_args)
        self.assertTrue(server_args.allow_auto_truncate)

    def test_pd_prefill_dcp_warns_about_performance(self):
        server_args = ServerArgs(
            model_path="dummy",
            disaggregation_mode="prefill",
            dcp_size=4,
        )
        with self.assertLogs(pd_disaggregation_hook.logger, level="WARNING") as logs:
            handle_pd_disaggregation(server_args)
        self.assertIn("without improving prefill performance", "\n".join(logs.output))

    def test_pd_decode_dcp_disables_radix_cache(self):
        server_args = self._load_balance_args(
            disaggregation_mode="decode",
            disaggregation_transfer_backend="mooncake",
            dcp_size=4,
        )
        self.assertTrue(resolution_result(server_args, "disable_radix_cache"))

    def test_pd_decode_dcp_allows_fake_transfer_backend(self):
        server_args = self._load_balance_args(
            disaggregation_mode="decode",
            disaggregation_transfer_backend="fake",
            dcp_size=4,
        )
        self.assertTrue(resolution_result(server_args, "disable_radix_cache"))

    def test_pd_decode_radix_cache_rejects_hisparse(self):
        server_args = ServerArgs(
            model_path="dummy",
            disaggregation_mode="decode",
            disaggregation_decode_enable_radix_cache=True,
            disaggregation_transfer_backend="nixl",
            enable_hisparse=True,
        )
        with self.assertRaises(ValueError) as context:
            handle_pd_disaggregation(server_args)

        self.assertIn(
            "--disaggregation-decode-enable-radix-cache is incompatible with "
            "--enable-hisparse",
            str(context.exception),
        )

    def test_pd_decode_radix_cache_rejects_fake_backend(self):
        server_args = ServerArgs(
            model_path="dummy",
            disaggregation_mode="decode",
            disaggregation_decode_enable_radix_cache=True,
            disaggregation_transfer_backend="fake",
        )
        with self.assertRaises(ValueError) as context:
            handle_pd_disaggregation(server_args)

        self.assertIn(
            "--disaggregation-decode-enable-radix-cache is incompatible "
            "with --disaggregation-transfer-backend fake",
            str(context.exception),
        )

    def test_pd_decode_radix_cache_prompt_only_needs_the_decode_radix_cache(self):
        for mode, radix in (("decode", False), ("prefill", False), ("null", False)):
            server_args = ServerArgs(
                model_path="dummy",
                disaggregation_mode=mode,
                disaggregation_decode_enable_radix_cache=radix,
                disaggregation_decode_radix_cache_prompt_only=True,
                disaggregation_transfer_backend="nixl",
            )
            with self.assertRaisesRegex(
                ValueError, "--disaggregation-decode-radix-cache-prompt-only requires"
            ):
                handle_pd_disaggregation(server_args)

        server_args = self._load_balance_args(
            disaggregation_mode="decode",
            disaggregation_decode_enable_radix_cache=True,
            disaggregation_decode_radix_cache_prompt_only=True,
            disaggregation_transfer_backend="nixl",
        )
        self.assertFalse(resolution_result(server_args, "disable_radix_cache"))

    def test_pd_decode_radix_cache_allows_mooncake_tcp(self):
        server_args = self._load_balance_args(
            disaggregation_mode="decode",
            disaggregation_decode_enable_radix_cache=True,
            disaggregation_transfer_backend="mooncake_tcp",
        )

        self.assertFalse(resolution_result(server_args, "disable_radix_cache"))
        self.assertEqual(
            resolution_result(server_args, "disaggregation_transfer_backend"),
            "mooncake",
        )

    def test_pd_decode_hicache_allows_rust_tree_core(self):
        server_args = ServerArgs(
            model_path="dummy",
            disaggregation_mode="decode",
            disaggregation_decode_enable_radix_cache=True,
            disaggregation_transfer_backend="nixl",
            enable_hierarchical_cache=True,
        )
        with envs.SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND.override("rust"):
            handle_pd_disaggregation(server_args)

        self.assertFalse(resolution_result(server_args, "disable_radix_cache"))


class TestPdDecodeExtraSlots(CustomTestCase):
    """The in-transfer slot reserve is this worker's share of the global
    --max-running-requests, and must agree with how the request pool is sized:
    floored, but never below 1. A bare floor reserved zero headroom whenever
    the cap fell below the dp size.
    """

    def _extra_slots(self, **kwargs) -> int:
        server_args = ServerArgs(
            model_path="dummy",
            disaggregation_mode="decode",
            disaggregation_transfer_backend="nixl",
            **kwargs,
        )
        handle_pd_disaggregation(server_args)
        return resolution_result(server_args, "disaggregation_decode_extra_slots")

    def test_cap_below_dp_size_still_reserves_headroom(self):
        # 1 // 4 floored to zero per-worker requests, and so to zero headroom.
        self.assertEqual(self._extra_slots(max_running_requests=1, dp_size=4), 2)

    def test_uneven_split_floors_like_the_request_pool(self):
        # 100 // 8 == 12; every pool splits the cap the same way, so does this.
        self.assertEqual(self._extra_slots(max_running_requests=100, dp_size=8), 24)


class TestSkipTokenizerInit(unittest.TestCase):
    def test_skip_tokenizer_worker_counts(self):
        # Tokenizer fanout is preserved in both modes. The Python server's
        # detokenizer workers only decode, so with no decode work they are
        # coerced to 1; Rust-server mode starts none and skips the coercion.
        for rust_server, detokenizer_worker_num in ((False, 1), (True, 3)):
            with (
                self.subTest(rust_server=rust_server),
                envs.SGLANG_RUST_SERVER.override(rust_server),
            ):
                server_args = ServerArgs(
                    model_path="dummy",
                    skip_tokenizer_init=True,
                    tokenizer_worker_num=4,
                    detokenizer_worker_num=3,
                )

                handle_tokenizer_batching(server_args)

                self.assertEqual(
                    resolution_result(server_args, "tokenizer_worker_num"), 4
                )
                self.assertEqual(
                    resolution_result(server_args, "detokenizer_worker_num"),
                    detokenizer_worker_num,
                )


class TestHiSparseDsaBackendPolicy(CustomTestCase):
    # The backend selection moved to the resolution pipeline; these policy
    # tests drive the pass through its read-only view.
    @staticmethod
    def _resolve(kv_cache_dtype, *, hf_config=None, capability=(9, 0), **kw):
        from types import SimpleNamespace

        from sglang.srt.arg_groups.model_override_base import ResolvedView
        from sglang.srt.arg_groups.overrides import _dsa_split_backend_resolution

        hf = hf_config or SimpleNamespace(architectures=["DeepseekV32ForCausalLM"])
        defaults = dict(
            kv_cache_dtype=kv_cache_dtype,
            dsa_prefill_backend=None,
            dsa_decode_backend=None,
            enable_hisparse=True,
        )
        defaults.update(kw)
        view = ResolvedView(
            SimpleNamespace(
                _model_config=SimpleNamespace(
                    hf_config=hf, kv_lora_rank=512, qk_rope_head_dim=64
                ),
                **defaults,
            )
        )
        with (
            patch("sglang.srt.configs.model_config.is_deepseek_dsa", return_value=True),
            override_platform(is_npu=False),
            override_platform(is_xpu=False),
            patch("torch.cuda.get_device_capability", return_value=capability),
        ):
            declared = _dsa_split_backend_resolution(view)
        return {
            "dsa_prefill_backend": declared.get(
                "dsa_prefill_backend", defaults["dsa_prefill_backend"]
            ),
            "dsa_decode_backend": declared.get(
                "dsa_decode_backend", defaults["dsa_decode_backend"]
            ),
        }

    @override_platform(is_hip=False, is_xpu=False)
    def test_hisparse_defaults_to_flashmla_sparse_on_cuda_bfloat16(self):
        resolved = self._resolve("bfloat16")

        self.assertEqual(resolved["dsa_prefill_backend"], "flashmla_sparse")
        self.assertEqual(resolved["dsa_decode_backend"], "flashmla_sparse")

    @override_platform(is_hip=False, is_xpu=False)
    def test_hisparse_cuda_fp8_defaults_respect_kpool_tails(self):
        """FP8 KPool tails must not reach a fixed-width FlashMLA decode path."""
        from sglang.kernels.ops.attention.flash_mla_sm120 import (
            _validate_flashinfer_sparse_mla_backend,
        )

        resolved = self._resolve("fp8_e4m3")
        self.assertEqual(
            resolved,
            dict(dsa_prefill_backend="flashmla_kv", dsa_decode_backend="flashmla_kv"),
        )

        explicit = dict(dsa_prefill_backend="tilelang", dsa_decode_backend="tilelang")
        self.assertEqual(self._resolve("fp8_e4m3", **explicit), explicit)
        with self.assertRaisesRegex(ValueError, "both DSA backends"):
            self._resolve("fp8_e4m3", dsa_decode_backend="tilelang")
        with self.assertRaisesRegex(ValueError, "dcp-size"):
            self._resolve("fp8_e4m3", **explicit, dcp_size=2)

        for arch in ("GlmMoeDsaForCausalLM", "DeepseekV32ForCausalLM"):
            config = SimpleNamespace(architectures=[arch], index_kpool=4)
            for capability in ((9, 0), (12, 0)):
                with self.subTest(arch=arch, capability=capability):
                    resolved = self._resolve(
                        "fp8_e4m3", hf_config=config, capability=capability
                    )
                    self.assertEqual(resolved, explicit)
                    self.assertFalse(
                        _validate_flashinfer_sparse_mla_backend(
                            model_arch=arch,
                            device_sm_major=capability[0],
                            kv_cache_dtype=torch.float8_e4m3fn,
                            prefill_impl=resolved["dsa_prefill_backend"],
                            decode_impl=resolved["dsa_decode_backend"],
                            index_kpool=config.index_kpool,
                        )
                    )
            # A compatible explicit phase also supplies the missing phase's
            # default; a packed-FP8 backend must fail before pool allocation.
            for attr in ("dsa_prefill_backend", "dsa_decode_backend"):
                with self.subTest(arch=arch, explicit_phase=attr):
                    self.assertEqual(
                        self._resolve(
                            "fp8_e4m3", hf_config=config, **{attr: "tilelang"}
                        ),
                        explicit,
                    )
                    for backend in ("flashmla_kv", "flashinfer_sparse_mla"):
                        with self.subTest(backend=backend):
                            with self.assertRaisesRegex(
                                ValueError, "index_kpool.*tilelang"
                            ):
                                self._resolve(
                                    "fp8_e4m3", hf_config=config, **{attr: backend}
                                )

        # The new policy is specific to HiSparse FP8 KPool. Preserve the
        # existing Hopper defaults outside HiSparse, and BF16's sparse path.
        config = SimpleNamespace(architectures=["GlmMoeDsaForCausalLM"], index_kpool=4)
        self.assertEqual(
            self._resolve("fp8_e4m3", hf_config=config, enable_hisparse=False),
            dict(dsa_prefill_backend="flashmla_kv", dsa_decode_backend="flashmla_kv"),
        )
        self.assertEqual(
            self._resolve("bfloat16", hf_config=config),
            dict(
                dsa_prefill_backend="flashmla_sparse",
                dsa_decode_backend="flashmla_sparse",
            ),
        )

    @override_platform(is_hip=False, is_xpu=False)
    def test_hisparse_accepts_flashinfer_sparse_mla_on_cuda_fp8(self):
        """SM120 GLM DSA resolves both DSA backends to flashinfer_sparse_mla, so
        the fp8 hisparse allow-set must admit it or --enable-hisparse cannot
        start there at all. The device/arch narrowing happens later, in
        _validate_flashinfer_sparse_mla_backend."""
        server_args = ServerArgs(
            model_path="dummy",
            enable_hisparse=True,
            kv_cache_dtype="fp8_e4m3",
            dsa_prefill_backend="flashinfer_sparse_mla",
            dsa_decode_backend="flashinfer_sparse_mla",
        )

        validate_hisparse_dsa_backend(server_args, "dsa_prefill_backend", "prefill")
        validate_hisparse_dsa_backend(server_args, "dsa_decode_backend", "decode")

    @override_platform(is_hip=True)
    def test_hisparse_defaults_to_tilelang_on_rocm(self):
        resolved = self._resolve("bfloat16")

        self.assertEqual(resolved["dsa_prefill_backend"], "tilelang")
        self.assertEqual(resolved["dsa_decode_backend"], "tilelang")

    @override_platform(is_hip=True)
    def test_hisparse_preserves_rocm_user_backend_and_defaults_missing_side(self):
        resolved = self._resolve("bfloat16", dsa_prefill_backend="tilelang")

        self.assertEqual(resolved["dsa_prefill_backend"], "tilelang")
        self.assertEqual(resolved["dsa_decode_backend"], "tilelang")

    @override_platform(is_hip=True)
    def test_hisparse_accepts_aiter_backend_on_rocm(self):
        server_args = ServerArgs(
            model_path="dummy",
            enable_hisparse=True,
            kv_cache_dtype="bfloat16",
            dsa_prefill_backend="aiter",
            dsa_decode_backend="aiter",
        )

        validate_hisparse_dsa_backend(server_args, "dsa_prefill_backend", "prefill")
        validate_hisparse_dsa_backend(server_args, "dsa_decode_backend", "decode")

    @override_platform(is_hip=True)
    def test_hisparse_rejects_cuda_backend_on_rocm(self):
        server_args = ServerArgs(
            model_path="dummy",
            enable_hisparse=True,
            kv_cache_dtype="bfloat16",
            dsa_prefill_backend="flashmla_sparse",
        )

        with self.assertRaisesRegex(ValueError, "tilelang"):
            validate_hisparse_dsa_backend(server_args, "dsa_prefill_backend", "prefill")

    @override_platform(is_hip=False, is_xpu=False)
    def test_hisparse_rejects_rocm_backend_on_cuda(self):
        server_args = ServerArgs(
            model_path="dummy",
            enable_hisparse=True,
            kv_cache_dtype="bfloat16",
            dsa_decode_backend="tilelang",
        )

        with self.assertRaisesRegex(ValueError, "flashmla_sparse"):
            validate_hisparse_dsa_backend(server_args, "dsa_decode_backend", "decode")

    @override_platform(is_hip=False, is_xpu=True)
    def test_hisparse_accepts_intel_xpu_backend_on_xpu(self):
        server_args = ServerArgs(
            model_path="dummy",
            enable_hisparse=True,
            kv_cache_dtype="bfloat16",
            dsa_prefill_backend="intel_xpu",
            dsa_decode_backend="intel_xpu",
        )

        validate_hisparse_dsa_backend(server_args, "dsa_prefill_backend", "prefill")
        validate_hisparse_dsa_backend(server_args, "dsa_decode_backend", "decode")

    @override_platform(is_hip=False, is_xpu=True)
    def test_hisparse_default_backend_is_allowed_on_xpu(self):
        self.assertIn(
            _hisparse_default_backend("bfloat16"),
            _hisparse_allowed_backends("bfloat16"),
        )

    @override_platform(is_hip=False, is_xpu=True)
    def test_hisparse_rejects_fp8_kv_cache_on_xpu(self):
        server_args = ServerArgs(
            model_path="dummy",
            enable_hisparse=True,
            kv_cache_dtype="fp8_e4m3",
            dsa_decode_backend="intel_xpu",
        )
        # The message must name the dtype to switch to: the allow-set is empty
        # here, so "use one of []" and "omit the option" are both dead ends.
        with self.assertRaisesRegex(ValueError, r"fp8_e4m3.*--kv-cache-dtype=bfloat16"):
            validate_hisparse_dsa_backend(server_args, "dsa_decode_backend", "decode")

    @override_platform(is_hip=False, is_xpu=True)
    def test_hisparse_rejects_cuda_backend_on_xpu(self):
        server_args = ServerArgs(
            model_path="dummy",
            enable_hisparse=True,
            kv_cache_dtype="bfloat16",
            dsa_decode_backend="flashmla_sparse",
        )
        with self.assertRaisesRegex(ValueError, "intel_xpu"):
            validate_hisparse_dsa_backend(server_args, "dsa_decode_backend", "decode")

    def test_intel_xpu_is_a_dsa_backend_cli_choice(self):
        parser = server_args_module.argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        args = parser.parse_args(
            [
                "--model-path",
                "dummy",
                "--dsa-prefill-backend",
                "intel_xpu",
                "--dsa-decode-backend",
                "intel_xpu",
            ]
        )
        self.assertEqual(args.dsa_prefill_backend, "intel_xpu")
        self.assertEqual(args.dsa_decode_backend, "intel_xpu")

    def test_hisparse_accepts_bfloat16_kv_cache_dtype(self):
        server_args = ServerArgs(
            model_path="dummy",
            enable_hisparse=True,
            kv_cache_dtype="bfloat16",
        )

        validate_hisparse_kv_cache_dtype(server_args)

    def test_hisparse_accepts_fp8_e4m3_kv_cache_dtype(self):
        server_args = ServerArgs(
            model_path="dummy",
            enable_hisparse=True,
            kv_cache_dtype="fp8_e4m3",
        )

        validate_hisparse_kv_cache_dtype(server_args)

    def test_hisparse_rejects_unsupported_kv_cache_dtype(self):
        server_args = ServerArgs(
            model_path="dummy",
            enable_hisparse=True,
            kv_cache_dtype="float16",
        )

        with self.assertRaisesRegex(ValueError, r"fp8_e4m3"):
            validate_hisparse_kv_cache_dtype(server_args)

    def test_hisparse_rejects_adaptive_speculation(self):
        server_args = ServerArgs(
            model_path="dummy",
            enable_hisparse=True,
            disable_radix_cache=True,
            speculative_algorithm="EAGLE",
            speculative_eagle_topk=1,
            speculative_adaptive=True,
        )
        model_config = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["GlmMoeDsaForCausalLM"])
        )

        with (
            patch(
                "sglang.srt.arg_groups.hisparse_hook.model_config_of",
                return_value=model_config,
            ),
            patch(
                "sglang.srt.configs.model_config.is_deepseek_dsa",
                return_value=True,
            ),
        ):
            with self.assertRaisesRegex(ValueError, "speculative-adaptive"):
                validate_hisparse(server_args)

    def _validate_hisparse_with_spec(self, algorithm):
        server_args = ServerArgs(
            model_path="dummy",
            enable_hisparse=True,
            disable_radix_cache=True,
            speculative_algorithm=algorithm,
            speculative_eagle_topk=1,
        )
        model_config = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["GlmMoeDsaForCausalLM"])
        )

        with (
            override_platform(is_xpu=False),
            patch(
                "sglang.srt.arg_groups.hisparse_hook.model_config_of",
                return_value=model_config,
            ),
            patch(
                "sglang.srt.configs.model_config.is_deepseek_dsa",
                return_value=True,
            ),
        ):
            validate_hisparse(server_args)

    def test_hisparse_accepts_dflash_speculation(self):
        self._validate_hisparse_with_spec("DFLASH")

    def test_hisparse_rejects_unvalidated_speculation(self):
        with self.assertRaisesRegex(ValueError, "has not validated"):
            self._validate_hisparse_with_spec("NGRAM")


class TestFa4PageSizeAutoForce(CustomTestCase):
    """FA4 requires page_size 128 for non-MLA models on SM100. The auto-force
    must trigger for `--attention-backend fa4` (combined) too, not only for the
    explicit `--prefill-attention-backend fa4` path."""

    def _make_args(self, attention_backend, prefill=None, decode=None, page_size=1):
        args = ServerArgs(model_path="dummy")
        args.attention_backend = attention_backend
        args.prefill_attention_backend = prefill
        args.decode_attention_backend = decode
        args.page_size = page_size
        # Short-circuit model_config_of(): the fa4 page_size branch only needs
        # use_mla_backend() (mocked) and override_platform(is_sm100=...), not a
        # real model_config. Pre-set the attribute so get_model_config returns
        # early without touching ModelConfig.from_server_args.
        args._model_config = MagicMock()
        return args

    @override_platform(is_sm100=True)
    def test_combined_attention_backend_fa4_forces_page_size_128(self):
        # `--attention-backend fa4` (combined): prefill/decode fields stay None.
        args = self._make_args(attention_backend="fa4")

        handle_attention_backend_compatibility(args)

        from sglang.srt.arg_groups.model_override_base import resolved_view

        self.assertEqual(args.page_size, 1)  # the field stays pristine
        self.assertEqual(resolved_view(args).page_size, 128)

    @override_platform(is_sm100=True)
    def test_explicit_prefill_fa4_forces_page_size_128(self):
        # `--prefill-attention-backend fa4`: the previously-covered path.
        args = self._make_args(attention_backend=None, prefill="fa4", page_size=1)

        handle_attention_backend_compatibility(args)

        from sglang.srt.arg_groups.model_override_base import resolved_view

        self.assertEqual(args.page_size, 1)  # the field stays pristine
        self.assertEqual(resolved_view(args).page_size, 128)


class TestContextParallelServerArgs(CustomTestCase):
    def setUp(self):
        self.parser = server_args_module.argparse.ArgumentParser()
        ServerArgs.add_cli_args(self.parser)

    def _new_cp_args(self, **overrides):
        # Constructed, not conjured: a Struct has no uninitialized form, and
        # every field this case does not name wants its declared default
        # anyway.
        defaults = dict(
            enable_prefill_cp=False,
            cp_strategy=None,
            model_path="instance://127.0.0.1:8000/dummy",
            attn_cp_size=1,
            tp_size=1,
            dp_size=1,
            moe_dp_size=1,
            ep_size=1,
            pp_size=1,
            dcp_size=1,
            enable_aiter_allreduce_fusion=False,
        )
        defaults.update(overrides)
        return ServerArgs(**defaults)

    def test_cp_decode_attn_mode(self):
        base = ["--model-path", "dummy", "--enable-prefill-cp"]
        self.assertIsNone(self.parser.parse_args(base).cp_decode_attn_mode)
        for mode in ("tp", "dp"):
            with self.subTest(mode=mode):
                args = self.parser.parse_args([*base, "--cp-decode-attn-mode", mode])
                self.assertEqual(args.cp_decode_attn_mode, mode)
        with self.assertRaises(SystemExit):
            self.parser.parse_args([*base, "--cp-decode-attn-mode", "invalid"])

    def test_canonical_prefill_cp_requires_strategy(self):
        args = self.parser.parse_args(["--model", "dummy", "--enable-prefill-cp"])

        self.assertTrue(resolution_result(args, "enable_prefill_cp"))
        self.assertIsNone(resolution_result(args, "cp_strategy"))

        server_args = self._new_cp_args(
            enable_prefill_cp=resolution_result(args, "enable_prefill_cp"),
            cp_strategy=resolution_result(args, "cp_strategy"),
        )
        with self.assertRaisesRegex(ValueError, "--cp-strategy"):
            handle_context_parallelism(server_args)

    @override_platform(is_hip=False, is_npu=False)
    def test_deepseek_v32_prefill_cp_rejects_zigzag(self):
        server_args = self._new_cp_args(
            model_path="deepseek-ai/DeepSeek-V3.2",
            enable_prefill_cp=True,
            cp_strategy="zigzag",
        )
        server_args._model_config = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["DeepseekV32ForCausalLM"]),
            hf_text_config=SimpleNamespace(model_type="deepseek_v32"),
            is_multimodal=False,
        )

        with self.assertRaisesRegex(ValueError, "DeepSeek V3.2.*interleave"):
            handle_context_parallelism(server_args)

    def test_sharded_padded_cp_kv_layout_refuses_unified_memory(self):
        for unified in (False, True):
            with (
                self.subTest(unified=unified),
                patch(
                    "sglang.srt.layers.cp.base.is_cp_sharded_padded", return_value=True
                ),
            ):
                server_args = self._new_cp_args(enable_unified_memory=unified)
                if unified:
                    with self.assertRaisesRegex(
                        ValueError, "--enable-unified-memory does not support"
                    ):
                        handle_context_parallelism(server_args)
                else:
                    handle_context_parallelism(server_args)

    def test_generic_v1_cp_options_are_not_public_cli(self):
        removed_options = (
            ("--enable-cp-decode-attn-tp", []),
            ("--enable-prefill-context-parallel", []),
            ("--enable-nsa-prefill-context-parallel", []),
            ("--nsa-prefill-cp-mode", ["round-robin-split"]),
            ("--enable-dsa-prefill-context-parallel", []),
            ("--dsa-prefill-cp-mode", ["round-robin-split"]),
            ("--prefill-cp-mode", ["in-seq-split"]),
        )

        for option, values in removed_options:
            with self.subTest(option=option), self.assertRaises(SystemExit):
                self.parser.parse_args(["--model", "dummy", option, *values])

    def test_context_parallel_handler_initializes_cp_strategy(self):
        server_args = self._new_cp_args(
            enable_prefill_cp=True,
            cp_strategy="interleave",
            attn_cp_size=2,
            tp_size=2,
        )

        handle_context_parallelism(server_args)

        self.assertTrue(is_cp_enabled())
        self.assertTrue(is_interleave())


class TestFlashinferA2ADispatchType(CustomTestCase):
    def setUp(self):
        self._nvfp4_env_backup = os.environ.get("SGLANG_MOE_NVFP4_DISPATCH")
        envs.SGLANG_MOE_NVFP4_DISPATCH.clear()

    def tearDown(self):
        if self._nvfp4_env_backup is None:
            envs.SGLANG_MOE_NVFP4_DISPATCH.clear()
        else:
            os.environ["SGLANG_MOE_NVFP4_DISPATCH"] = self._nvfp4_env_backup

    def _make_args(
        self,
        quantization=None,
        dispatch_type=None,
        runner_backend="flashinfer_trtllm_routed",
        attn_dp_size=4,
        attn_cp_size=1,
        tp_size=4,
    ):
        server_args = ServerArgs(
            model_path="dummy",
            quantization=quantization,
            moe_a2a_backend="flashinfer_nvlink_one_sided",
            moe_runner_backend=runner_backend,
            flashinfer_a2a_dispatch_type=dispatch_type,
            attn_dp_size=attn_dp_size,
            attn_cp_size=attn_cp_size,
            tp_size=tp_size,
        )
        server_args._model_config = SimpleNamespace(
            nvfp4_moe_meta=None,
            hf_config=SimpleNamespace(architectures=["Qwen3MoeForCausalLM"]),
        )
        return server_args

    def test_auto_resolves_mxfp8_and_normalizes_trtllm(self):
        server_args = self._make_args(
            quantization="mxfp8",
            dispatch_type="auto",
            runner_backend="flashinfer_trtllm",
        )
        handle_a2a_moe(server_args)

        self.assertEqual(
            resolution_result(server_args, "moe_runner_backend"),
            "flashinfer_trtllm_routed",
        )
        self.assertEqual(
            resolution_result(server_args, "flashinfer_a2a_dispatch_type"), "mxfp8"
        )

    def test_accepts_attention_tp_inside_dp_attention(self):
        handle_a2a_moe(
            self._make_args(quantization="modelopt_fp4", attn_dp_size=4, tp_size=8)
        )

    def test_rejects_attention_cp_inside_dp_attention(self):
        """The dispatcher sizes attn_dp * attn_tp EP sources, so attention CP
        would leave EP ranks it does not count."""
        with self.assertRaises(AssertionError):
            handle_a2a_moe(
                self._make_args(
                    quantization="modelopt_fp4",
                    attn_dp_size=2,
                    attn_cp_size=2,
                    tp_size=8,
                )
            )

    def test_rejects_attention_tp_without_dp_attention(self):
        with self.assertRaises(AssertionError):
            handle_a2a_moe(
                self._make_args(quantization="modelopt_fp4", attn_dp_size=1, tp_size=8)
            )

    def test_auto_resolves_modelopt_fp4_to_nvfp4(self):
        server_args = self._make_args(quantization="modelopt_fp4", dispatch_type="auto")
        handle_a2a_moe(server_args)

        self.assertEqual(
            resolution_result(server_args, "flashinfer_a2a_dispatch_type"), "nvfp4"
        )

    def test_auto_resolves_hybrid_nvfp4_metadata_to_nvfp4(self):
        server_args = self._make_args(quantization="fp8", dispatch_type="auto")
        server_args._model_config.nvfp4_moe_meta = {}
        handle_a2a_moe(server_args)

        self.assertEqual(
            resolution_result(server_args, "flashinfer_a2a_dispatch_type"), "nvfp4"
        )

    def test_unspecified_preserves_legacy_nvfp4_auto_enable(self):
        server_args = self._make_args(quantization="modelopt_fp4")
        handle_a2a_moe(server_args)

        self.assertIsNone(server_args.flashinfer_a2a_dispatch_type)
        self.assertTrue(envs.SGLANG_MOE_NVFP4_DISPATCH.get())

    def test_unspecified_getter_preserves_legacy_bf16_fallback(self):
        with get_context().override_server_args(
            flashinfer_a2a_dispatch_type=None,
            quantization="mxfp8",
        ):
            self.assertEqual(
                get_flashinfer_a2a_dispatch_type(),
                FlashinferA2ADispatchType.BF16,
            )

    def test_runtime_getter_rejects_unresolved_auto(self):
        with get_context().override_server_args(
            flashinfer_a2a_dispatch_type="auto",
        ):
            with self.assertRaisesRegex(RuntimeError, "must resolve it"):
                get_flashinfer_a2a_dispatch_type()

    def test_explicit_nvfp4_checks_hybrid_metadata_for_mxfp8_quantization(self):
        server_args = self._make_args(quantization="mxfp8", dispatch_type="nvfp4")
        server_args._model_config.nvfp4_moe_meta = {}
        handle_a2a_moe(server_args)

        self.assertEqual(
            resolution_result(server_args, "flashinfer_a2a_dispatch_type"), "nvfp4"
        )

    def test_explicit_bf16_overrides_auto(self):
        server_args = self._make_args(quantization="modelopt_fp4", dispatch_type="bf16")
        handle_a2a_moe(server_args)

        self.assertEqual(
            resolution_result(server_args, "flashinfer_a2a_dispatch_type"), "bf16"
        )

    def test_legacy_env_maps_to_dispatch_type(self):
        with envs.SGLANG_MOE_NVFP4_DISPATCH.override("1"):
            server_args = self._make_args(quantization="modelopt_fp4")
            handle_a2a_moe(server_args)
        self.assertIsNone(server_args.flashinfer_a2a_dispatch_type)

        with envs.SGLANG_MOE_NVFP4_DISPATCH.override("0"):
            server_args = self._make_args(quantization="modelopt_fp4")
            handle_a2a_moe(server_args)
        self.assertIsNone(server_args.flashinfer_a2a_dispatch_type)

    def test_legacy_env_conflicts_with_explicit_cli(self):
        with envs.SGLANG_MOE_NVFP4_DISPATCH.override("1"):
            server_args = self._make_args(
                quantization="modelopt_fp4", dispatch_type="bf16"
            )
            with self.assertRaisesRegex(
                ValueError, "SGLANG_MOE_NVFP4_DISPATCH cannot be set"
            ):
                handle_a2a_moe(server_args)

    def test_mxfp8_dispatch_requires_mxfp8_quantization(self):
        server_args = self._make_args(quantization="fp8", dispatch_type="mxfp8")
        with self.assertRaisesRegex(ValueError, "requires --quantization mxfp8"):
            handle_a2a_moe(server_args)

    def test_explicit_dispatch_type_requires_flashinfer_a2a(self):
        server_args = ServerArgs(
            model_path="dummy",
            moe_a2a_backend="none",
            flashinfer_a2a_dispatch_type="bf16",
        )
        with self.assertRaisesRegex(ValueError, "requires --moe-a2a-backend"):
            handle_a2a_moe(server_args)


class TestFlashinferMegaMoeConfig(CustomTestCase):
    def setUp(self):
        self._combine_dtype_backup = os.environ.get(
            "SGLANG_FLASHINFER_MEGAMOE_COMBINE_DTYPE"
        )
        self._ikr_backup = os.environ.get(
            "SGLANG_FLASHINFER_MEGAMOE_IN_KERNEL_FC2_REDUCE"
        )
        envs.SGLANG_FLASHINFER_MEGAMOE_COMBINE_DTYPE.clear()
        envs.SGLANG_FLASHINFER_MEGAMOE_IN_KERNEL_FC2_REDUCE.clear()

    def tearDown(self):
        if self._combine_dtype_backup is None:
            envs.SGLANG_FLASHINFER_MEGAMOE_COMBINE_DTYPE.clear()
        else:
            os.environ["SGLANG_FLASHINFER_MEGAMOE_COMBINE_DTYPE"] = (
                self._combine_dtype_backup
            )
        if self._ikr_backup is None:
            envs.SGLANG_FLASHINFER_MEGAMOE_IN_KERNEL_FC2_REDUCE.clear()
        else:
            os.environ["SGLANG_FLASHINFER_MEGAMOE_IN_KERNEL_FC2_REDUCE"] = (
                self._ikr_backup
            )

    def _make_args(
        self,
        architecture="DeepseekV4ForCausalLM",
        quantization="modelopt_fp4",
        *,
        is_fp4_experts=False,
        nvfp4_moe_meta=None,
    ):
        server_args = ServerArgs(
            model_path="dummy",
            quantization=quantization,
            moe_a2a_backend="flashinfer_megamoe",
            moe_runner_backend="flashinfer_megamoe",
            attn_dp_size=4,
            tp_size=4,
        )
        server_args._model_config = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=[architecture]),
            is_fp4_experts=is_fp4_experts,
            nvfp4_moe_meta=nvfp4_moe_meta,
        )
        return server_args

    @patch("sglang.srt.arg_groups.moe_hook.is_sm100_supported", return_value=True)
    def test_megamoe_accepts_audited_model_architectures(self, _):
        supported = (
            "DeepseekV2ForCausalLM",
            "DeepseekV3ForCausalLM",
            "DeepseekV32ForCausalLM",
            "DeepseekV4ForCausalLM",
            "Glm4MoeForCausalLM",
            "GlmMoeDsaForCausalLM",
            "KimiK3ForConditionalGeneration",
            "KimiK3LinearForCausalLM",
            "NemotronHForCausalLM",
            "NemotronHPuzzleForCausalLM",
            "Qwen2MoeForCausalLM",
            "Qwen3MoeForCausalLM",
        )
        for architecture in supported:
            with self.subTest(architecture=architecture):
                handle_a2a_moe(self._make_args(architecture))

    def test_megamoe_rejects_unaudited_model_architecture(self):
        with self.assertRaisesRegex(
            ValueError,
            "not validated for model architectures.*UnsupportedMoeForCausalLM",
        ):
            handle_a2a_moe(self._make_args("UnsupportedMoeForCausalLM"))

    @patch("sglang.srt.arg_groups.moe_hook.is_sm100_supported", return_value=True)
    def test_megamoe_accepts_supported_quantization_formats(self, _):
        supported = (
            {"quantization": "modelopt_fp4"},
            {"quantization": "mxfp8"},
            {"quantization": "fp8", "is_fp4_experts": True},
            {"quantization": "modelopt_mixed", "nvfp4_moe_meta": {}},
        )
        for config in supported:
            with self.subTest(config=config):
                handle_a2a_moe(self._make_args(**config))

    def test_megamoe_rejects_standard_fp8(self):
        with self.assertRaisesRegex(ValueError, "Standard FP8 MoE checkpoints"):
            handle_a2a_moe(self._make_args(quantization="fp8"))

    @patch("sglang.srt.arg_groups.moe_hook.is_sm100_supported", return_value=False)
    def test_megamoe_requires_sm100_for_all_quantization_formats(self, _):
        with self.assertRaisesRegex(ValueError, "requires an SM100-family"):
            handle_a2a_moe(self._make_args(quantization="fp8", is_fp4_experts=True))

    @patch("sglang.srt.arg_groups.moe_hook.is_sm100_supported", return_value=True)
    def test_megamoe_combine_dtype_accepts_quantized_values(self, _):
        with envs.SGLANG_FLASHINFER_MEGAMOE_COMBINE_DTYPE.override("nvfp4"):
            handle_a2a_moe(self._make_args())

        with envs.SGLANG_FLASHINFER_MEGAMOE_COMBINE_DTYPE.override("mxfp8"):
            handle_a2a_moe(self._make_args())

    @patch("sglang.srt.arg_groups.moe_hook.is_sm100_supported", return_value=True)
    def test_megamoe_combine_dtype_rejects_invalid_value(self, _):
        with envs.SGLANG_FLASHINFER_MEGAMOE_COMBINE_DTYPE.override("fp8"):
            with self.assertRaisesRegex(
                ValueError, "SGLANG_FLASHINFER_MEGAMOE_COMBINE_DTYPE"
            ):
                handle_a2a_moe(self._make_args())

    @patch("sglang.srt.arg_groups.moe_hook.is_sm100_supported", return_value=True)
    def test_megamoe_combine_dtype_conflicts_with_ikr(self, _):
        with envs.SGLANG_FLASHINFER_MEGAMOE_COMBINE_DTYPE.override("nvfp4"):
            with envs.SGLANG_FLASHINFER_MEGAMOE_IN_KERNEL_FC2_REDUCE.override("1"):
                with self.assertRaisesRegex(ValueError, "incompatible"):
                    handle_a2a_moe(self._make_args())


class TestPortArgs(unittest.TestCase):
    @patch("sglang.srt.server_args.tempfile.NamedTemporaryFile")
    def test_init_new_standard_case(self, mock_temp_file):
        mock_temp_file.return_value.name = "temp_file"

        server_args = ServerArgs(model_path="dummy")
        server_args.port = 30000
        server_args.nccl_port = None

        port_args = PortArgs.init_new(server_args)

        self.assertTrue(port_args.tokenizer_ipc_name.startswith("ipc://"))
        self.assertTrue(port_args.scheduler_input_ipc_name.startswith("ipc://"))
        self.assertTrue(port_args.detokenizer_ipc_name.startswith("ipc://"))
        self.assertIsInstance(port_args.nccl_port, int)

    @patch("sglang.srt.server_args.tempfile.NamedTemporaryFile")
    def test_init_new_builds_decoupled_spec_ipc_config(self, mock_temp_file):
        mock_temp_file.return_value.name = "temp_file"

        server_args = ServerArgs(model_path="dummy")
        server_args.nccl_port = None
        server_args.decoupled_spec_role = "verifier"
        server_args.decoupled_spec_bind_endpoint = "ipc:///tmp/v"
        server_args.decoupled_spec_connect_endpoints = ["ipc:///tmp/d"]
        server_args.decoupled_spec_rank = 0

        port_args = PortArgs.init_new(server_args)

        self.assertIsNotNone(port_args.decoupled_spec_ipc_config)
        self.assertEqual(port_args.decoupled_spec_ipc_config.rank, 0)
        self.assertEqual(
            port_args.decoupled_spec_ipc_config.bind_endpoint, "ipc:///tmp/v"
        )
        self.assertEqual(
            port_args.decoupled_spec_ipc_config.connect_endpoints, ("ipc:///tmp/d",)
        )

    @patch("sglang.srt.server_args.tempfile.NamedTemporaryFile")
    def test_init_new_no_decoupled_config_when_role_null(self, mock_temp_file):
        mock_temp_file.return_value.name = "temp_file"

        server_args = ServerArgs(model_path="dummy")
        server_args.nccl_port = None
        # decoupled_spec_role defaults to "null"

        port_args = PortArgs.init_new(server_args)

        self.assertIsNone(port_args.decoupled_spec_ipc_config)

    def test_init_new_decoupled_role_requires_endpoints(self):
        server_args = ServerArgs(model_path="dummy")
        server_args.nccl_port = None
        server_args.decoupled_spec_role = "drafter"
        # endpoints intentionally left as their None defaults

        with self.assertRaises(ValueError):
            PortArgs.init_new(server_args)

    def _assert_endpoint_ports_checked(self, port_args, wait_port_available):
        checked = [args[0] for args, _ in wait_port_available.call_args_list]
        for ipc_name in (
            port_args.tokenizer_ipc_name,
            port_args.scheduler_input_ipc_name,
            port_args.detokenizer_ipc_name,
        ):
            self.assertIn(int(ipc_name.rsplit(":", 1)[1]), checked)

    @patch("sglang.srt.server_args.wait_port_available")
    def test_init_new_with_single_node_dp_attention(self, wait_port_available):

        server_args = ServerArgs(model_path="dummy")
        server_args.port = 30000
        server_args.nccl_port = None
        server_args.attn_dp_size = 2
        server_args.nnodes = 1
        server_args.dist_init_addr = None

        port_args = PortArgs.init_new(server_args)

        self.assertTrue(port_args.tokenizer_ipc_name.startswith("tcp://127.0.0.1:"))
        self.assertTrue(
            port_args.scheduler_input_ipc_name.startswith("tcp://127.0.0.1:")
        )
        self.assertTrue(port_args.detokenizer_ipc_name.startswith("tcp://127.0.0.1:"))
        self.assertIsInstance(port_args.nccl_port, int)
        self._assert_endpoint_ports_checked(port_args, wait_port_available)

    @patch("sglang.srt.server_args.wait_port_available")
    def test_init_new_with_dp_rank(self, wait_port_available):
        # The Python server's DataParallelController hands rank 2 its port in
        # worker_ports, already bound. Rust-server mode has none, so it derives
        # the port as port_base + 6 + dp_rank, with port_base = dist_init_port
        # + 1, and checks that the port is free.
        for rust_server, worker_ports, scheduler_input_port in (
            (False, [25006, 25007, 25008, 25009], 25008),
            (True, None, 25001 + 6 + 2),
        ):
            wait_port_available.reset_mock()
            with (
                self.subTest(rust_server=rust_server),
                envs.SGLANG_RUST_SERVER.override(rust_server),
            ):
                server_args = ServerArgs(model_path="dummy")
                server_args.port = 30000
                server_args.nccl_port = None
                server_args.attn_dp_size = 4
                server_args.nnodes = 1
                server_args.dist_init_addr = "192.168.1.1:25000"

                port_args = PortArgs.init_new(
                    server_args, dp_rank=2, worker_ports=worker_ports
                )

                self.assertEqual(
                    port_args.scheduler_input_ipc_name,
                    f"tcp://192.168.1.1:{scheduler_input_port}",
                )
                self.assertEqual(
                    wait_port_available.call_args_list,
                    (
                        [call(scheduler_input_port, "scheduler_input_port")]
                        if rust_server
                        else []
                    ),
                )
                self.assertTrue(
                    port_args.tokenizer_ipc_name.startswith("tcp://192.168.1.1:")
                )
                self.assertTrue(
                    port_args.detokenizer_ipc_name.startswith("tcp://192.168.1.1:")
                )
                self.assertIsInstance(port_args.nccl_port, int)

    @patch("sglang.srt.server_args.wait_port_available")
    def test_init_new_with_ipv4_address(self, wait_port_available):
        server_args = ServerArgs(model_path="dummy")
        server_args.port = 30000
        server_args.nccl_port = None

        server_args.attn_dp_size = 2
        server_args.nnodes = 2
        server_args.dist_init_addr = "192.168.1.1:25000"

        port_args = PortArgs.init_new(server_args)

        self.assertTrue(port_args.tokenizer_ipc_name.startswith("tcp://192.168.1.1:"))
        self.assertTrue(
            port_args.scheduler_input_ipc_name.startswith("tcp://192.168.1.1:")
        )
        self.assertTrue(port_args.detokenizer_ipc_name.startswith("tcp://192.168.1.1:"))
        self.assertIsInstance(port_args.nccl_port, int)
        self._assert_endpoint_ports_checked(port_args, wait_port_available)

    def test_init_new_with_malformed_ipv4_address(self):
        server_args = ServerArgs(model_path="dummy")
        server_args.port = 30000
        server_args.nccl_port = None

        server_args.attn_dp_size = 2
        server_args.nnodes = 2
        server_args.dist_init_addr = "192.168.1.1"

        with self.assertRaises(ValueError) as context:
            PortArgs.init_new(server_args)

        self.assertIn("Missing port", str(context.exception))

    def test_init_new_with_malformed_ipv4_address_invalid_port(self):
        server_args = ServerArgs(model_path="dummy")
        server_args.port = 30000
        server_args.nccl_port = None

        server_args.attn_dp_size = 2
        server_args.nnodes = 2
        server_args.dist_init_addr = "192.168.1.1:abc"

        with self.assertRaises(ValueError):
            PortArgs.init_new(server_args)


class TestSSLArgs(unittest.TestCase):
    def _validate_ssl(self, **kwargs):
        server_args = ServerArgs(model_path="dummy", **kwargs)
        handle_ssl_validation(server_args)
        return server_args

    def test_ssl_keyfile_without_certfile_raises(self):
        with self.assertRaises(ValueError) as context:
            self._validate_ssl(ssl_keyfile="key.pem")
        self.assertIn("--ssl-certfile", str(context.exception))

    def test_ssl_certfile_without_keyfile_raises(self):
        with self.assertRaises(ValueError) as context:
            self._validate_ssl(ssl_certfile="cert.pem")
        self.assertIn("--ssl-keyfile", str(context.exception))

    def test_url_returns_http_without_ssl(self):
        server_args = ServerArgs(model_path="dummy")
        self.assertTrue(server_args.url().startswith("http://"))

    def test_url_rewrites_all_interfaces_to_loopback(self):
        server_args = ServerArgs(model_path="dummy", host="0.0.0.0")
        self.assertEqual(server_args.url(), "http://127.0.0.1:30000")

    def test_url_rewrites_empty_host_to_loopback(self):
        server_args = ServerArgs(model_path="dummy", host="")
        self.assertEqual(server_args.url(), "http://127.0.0.1:30000")

    @patch("os.path.isfile", return_value=True)
    def test_url_returns_https_with_ssl(self, _mock_isfile):
        server_args = self._validate_ssl(ssl_keyfile="key.pem", ssl_certfile="cert.pem")
        self.assertTrue(server_args.url().startswith("https://"))

    def test_ssl_verify_without_ssl(self):
        # the derived read lives with the rest of the SSL handling now

        server_args = ServerArgs(model_path="dummy")
        self.assertIs(ssl_verify_of(server_args), True)

    @patch("os.path.isfile", return_value=True)
    def test_ssl_verify_with_ssl_no_ca(self, _mock_isfile):
        server_args = self._validate_ssl(ssl_keyfile="key.pem", ssl_certfile="cert.pem")
        self.assertIs(ssl_verify_of(server_args), False)

    @patch("os.path.isfile", return_value=True)
    def test_ssl_verify_with_ssl_and_ca(self, _mock_isfile):
        server_args = self._validate_ssl(
            ssl_keyfile="key.pem",
            ssl_certfile="cert.pem",
            ssl_ca_certs="ca.pem",
        )
        self.assertEqual(ssl_verify_of(server_args), "ca.pem")

    def test_ssl_ca_certs_without_certfile_raises(self):
        with self.assertRaises(ValueError) as context:
            self._validate_ssl(ssl_ca_certs="ca.pem")
        self.assertIn("--ssl-ca-certs", str(context.exception))

    def test_ssl_keyfile_password_without_certfile_raises(self):
        with self.assertRaises(ValueError) as context:
            self._validate_ssl(ssl_keyfile_password="secret")
        self.assertIn("--ssl-keyfile-password", str(context.exception))

    def test_ssl_keyfile_not_found_raises(self):
        with self.assertRaises(ValueError) as context:
            self._validate_ssl(
                ssl_keyfile="/nonexistent/key.pem",
                ssl_certfile="/nonexistent/cert.pem",
            )
        self.assertIn("not found", str(context.exception))

    def test_ssl_certfile_not_found_raises(self):
        with tempfile.NamedTemporaryFile(suffix=".pem") as keyfile:
            with self.assertRaises(ValueError) as context:
                self._validate_ssl(
                    ssl_keyfile=keyfile.name,
                    ssl_certfile="/nonexistent/cert.pem",
                )
            self.assertIn("SSL certificate file not found", str(context.exception))

    def test_ssl_ca_certs_not_found_raises(self):
        with tempfile.NamedTemporaryFile(suffix=".pem") as keyfile:
            with tempfile.NamedTemporaryFile(suffix=".pem") as certfile:
                with self.assertRaises(ValueError) as context:
                    self._validate_ssl(
                        ssl_keyfile=keyfile.name,
                        ssl_certfile=certfile.name,
                        ssl_ca_certs="/nonexistent/ca.pem",
                    )
                self.assertIn(
                    "SSL CA certificates file not found", str(context.exception)
                )

    def test_enable_ssl_refresh_without_ssl_raises(self):
        with self.assertRaises(ValueError) as context:
            self._validate_ssl(enable_ssl_refresh=True)
        self.assertIn("--enable-ssl-refresh", str(context.exception))
        self.assertIn("--ssl-certfile", str(context.exception))

    def test_http_worker_reuseport_requires_multiple_uvicorn_workers(self):
        for kwargs in ({}, {"tokenizer_worker_num": 2, "enable_http2": True}):
            with self.subTest(**kwargs), self.assertRaises(ValueError) as context:
                self._validate_ssl(enable_http_worker_reuseport=True, **kwargs)
            self.assertIn("--enable-http-worker-reuseport", str(context.exception))
        self._validate_ssl(enable_http_worker_reuseport=True, tokenizer_worker_num=2)

    def test_enable_http2_needs_granian_only_on_the_python_frontend(self):
        # Real models run this validation; the Rust listener serves HTTP/2
        # itself, so only the Python frontend needs Granian. Both frontends
        # check the HTTP/2 settings.
        with patch.dict(sys.modules, {"granian": None}):
            for rust_server in (False, True):
                with (
                    self.subTest(rust_server=rust_server),
                    envs.SGLANG_RUST_SERVER.override(rust_server),
                ):
                    if rust_server:
                        self._validate_ssl(enable_http2=True)
                    else:
                        with self.assertRaisesRegex(ValueError, "'granian' package"):
                            self._validate_ssl(enable_http2=True)
                    with self.assertRaisesRegex(
                        ValueError, "--http2-max-concurrent-streams"
                    ):
                        self._validate_ssl(
                            enable_http2=True, http2_max_concurrent_streams=0
                        )

    @patch("os.path.isfile", return_value=True)
    def test_enable_ssl_refresh_with_ssl_accepted(self, _mock_isfile):
        server_args = self._validate_ssl(
            ssl_keyfile="key.pem",
            ssl_certfile="cert.pem",
            enable_ssl_refresh=True,
        )
        self.assertTrue(resolution_result(server_args, "enable_ssl_refresh"))


class TestHiCacheArgs(CustomTestCase):
    def test_host_receive_speculative_uses_shared_retraction_pool(self):
        """Speculation must still resolve host receive to the shared host pool."""
        for algorithm, threshold in (
            ("EAGLE", 0.0),
            ("EAGLE3", 0.0),
            ("NGRAM", 0.0),
            ("EAGLE", 0.8),
        ):
            with self.subTest(algorithm=algorithm, threshold=threshold):
                args = self._make_args(
                    disaggregation_mode="decode",
                    disaggregation_decode_host_receive_threshold=threshold,
                    speculative_algorithm=algorithm,
                )
                handle_pd_disaggregation(args)
                self.assertEqual(
                    resolution_result(args, "disaggregation_decode_retraction_backup"),
                    "host_pool",
                )
                handle_hicache(args)
                self.assertEqual(
                    resolution_result(args, "hicache_mem_layout"), "layer_first"
                )

        for overrides in ({}, {"disaggregation_decode_host_receive_threshold": 1.0}):
            with self.subTest(overrides=overrides):
                args = self._make_args(disaggregation_mode="decode", **overrides)
                self.assertEqual(args.disaggregation_decode_host_receive_threshold, 1.0)
                handle_pd_disaggregation(args)
                self.assertIsNone(
                    resolution_result(args, "disaggregation_decode_retraction_backup")
                )

        for threshold in (-0.1, 1.1, float("nan")):
            with self.subTest(threshold=threshold):
                args = self._make_args(
                    disaggregation_decode_host_receive_threshold=threshold
                )
                with self.assertRaisesRegex(ValueError, "must be between 0 and 1"):
                    handle_pd_disaggregation(args)

    def test_linker_mla_dedup_requires_mooncake_linker(self):
        for enabled, linker, backend in (
            (False, False, "mooncake"),
            (True, True, "mooncake"),
            (True, False, "mooncake"),
            (True, True, "mori"),
        ):
            with self.subTest(enabled=enabled, linker=linker, backend=backend):
                args = self._make_args(
                    enable_linker_mla_dedup=enabled,
                    enable_unified_cache_external_linker=linker,
                    unified_cache_external_linker_backend=backend,
                )
                if enabled and (not linker or backend != "mooncake"):
                    with self.assertRaisesRegex(ValueError, "requires the Mooncake"):
                        handle_hicache(args)
                else:
                    handle_hicache(args)

    def test_external_linker_rejects_the_hicache_storage_extra_config(self):
        for backend in ("mooncake", "mori"):
            with self.subTest(backend=backend):
                args = self._make_args(
                    enable_unified_cache_external_linker=True,
                    unified_cache_external_linker_backend=backend,
                    hicache_storage_backend_extra_config=json.dumps(
                        {"master_server_address": "host:50051"}
                    ),
                )
                with self.assertRaisesRegex(
                    ValueError, "--unified-cache-external-linker-config"
                ):
                    handle_hicache(args)

    def _make_args(self, **overrides) -> ServerArgs:
        # Not resolved: a dummy model path takes the pipeline's early return,
        # so `_handle_hicache` would never run. Its one prerequisite (the
        # host/device ratio default) is run by hand.
        args = ServerArgs(model_path="dummy", **overrides)
        handle_hicache_ratio_default(args)
        return args

    def _assert_hicache_fields(
        self,
        args: ServerArgs,
        *,
        expected_io_backend: str,
        expected_mem_layout: str,
        expected_decode_backend: str | None = None,
    ):
        self.assertEqual(
            resolution_result(args, "hicache_io_backend"), expected_io_backend
        )
        self.assertEqual(
            resolution_result(args, "hicache_mem_layout"), expected_mem_layout
        )
        if expected_decode_backend is not None:
            self.assertEqual(
                resolution_result(args, "decode_attention_backend"),
                expected_decode_backend,
            )

    def test_host_memory_mode_default_on_shared_memory_gpu(self):
        """On a GPU that shares memory with the host, an unset mode resolves
        to buffer_only with a small staging buffer when a storage backend is
        set; an explicit mode or size, no backend, or a discrete GPU keeps
        the given or default sizing."""
        file = {"hicache_storage_backend": "file"}
        cases = [
            # (integrated, overrides, expected mode, expected hicache_size)
            (True, file, "buffer_only", 4),
            (True, dict(file, hicache_size=8), "buffer_only", 8),
            (True, {}, "cache", 0),
            (True, dict(file, hicache_host_memory_mode="cache"), "cache", 0),
            (False, file, "cache", 0),
        ]
        for integrated, overrides, expected, expected_size in cases:
            with self.subTest(integrated=integrated, overrides=overrides):
                with override_platform(is_integrated_gpu=integrated):
                    args = self._make_args(enable_hierarchical_cache=True, **overrides)
                self.assertEqual(
                    resolution_result(args, "hicache_host_memory_mode"), expected
                )
                self.assertEqual(
                    resolution_result(args, "hicache_ratio"),
                    1.2 if expected == "buffer_only" else 2.0,
                )
                self.assertEqual(resolution_result(args, "hicache_size"), expected_size)

    def test_buffer_only_accepts_both_tree_cores(self):
        for backend in ("python", "rust"):
            args = self._make_args(
                enable_hierarchical_cache=True,
                hicache_host_memory_mode="buffer_only",
                hicache_storage_backend="file",
            )
            with envs.SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND.override(backend):
                handle_hicache(args)

    def test_dcp_storage_rejects_buffer_only(self):
        for dcp_size in (2, 8):
            for backend in ("file", "mooncake"):
                with self.subTest(dcp_size=dcp_size, backend=backend):
                    args = self._make_args(
                        enable_hierarchical_cache=True,
                        hicache_host_memory_mode="buffer_only",
                        hicache_storage_backend=backend,
                        dcp_size=dcp_size,
                        tp_size=dcp_size,
                    )
                    with (
                        patch(
                            "sglang.srt.arg_groups.hicache_hook.use_mla_backend",
                            return_value=True,
                        ),
                        self.assertRaisesRegex(NotImplementedError, "buffer_only"),
                    ):
                        handle_hicache(args)

    def test_buffer_only_resolves_write_back_to_write_through(self):
        """buffer_only has no retained host tier for write_back to defer
        writes into, so the mode resolves that policy to write_through
        instead of rejecting the launch. The rewrite is that narrow: an
        explicit write_through_selective stays as given, and the cache
        mode keeps write_back.
        """
        cases = [
            ("buffer_only", "write_back", "write_through"),
            ("buffer_only", "write_through", "write_through"),
            ("buffer_only", "write_through_selective", "write_through_selective"),
            ("cache", "write_back", "write_back"),
        ]
        for mode, policy, expected in cases:
            with self.subTest(mode=mode, policy=policy):
                args = self._make_args(
                    enable_hierarchical_cache=True,
                    hicache_host_memory_mode=mode,
                    hicache_storage_backend="file",
                    hicache_write_policy=policy,
                )
                handle_hicache(args)
                self.assertEqual(
                    resolution_result(args, "hicache_write_policy"), expected
                )

    def test_optimistic_prefill_allows_only_exercised_hicache_modes(self):
        common = {
            "enable_hierarchical_cache": True,
            "disaggregation_mode": "prefill",
            "optimistic_prefill_attempts": 3,
        }
        cases = [
            ({"hicache_write_policy": "write_back"}, 3),
            (
                {
                    "hicache_storage_backend": "file",
                    "hicache_host_memory_mode": "buffer_only",
                    "hicache_write_policy": "write_through",
                },
                3,
            ),
            ({"hicache_write_policy": "write_through"}, 3),
            (
                {
                    "hicache_storage_backend": "file",
                    "hicache_host_memory_mode": "cache",
                    "hicache_write_policy": "write_through",
                },
                0,
            ),
            (
                {
                    "hicache_storage_backend": "file",
                    "hicache_host_memory_mode": "buffer_only",
                    "hicache_write_policy": "write_through_selective",
                },
                0,
            ),
        ]
        for overrides, expected in cases:
            with self.subTest(overrides=overrides):
                args = ServerArgs(model_path="dummy", **common, **overrides)
                serving_hook.handle_other_validations(args)
                self.assertEqual(
                    resolution_result(args, "optimistic_prefill_attempts"), expected
                )

    def test_hicache_io_backend_and_mem_layout_compatibility(self):
        cases = [
            {
                "name": "default_kernel_page_first",
                "overrides": {
                    "enable_hierarchical_cache": True,
                },
                "expected_io_backend": "kernel",
                "expected_mem_layout": "page_first",
            },
            {
                "name": "kernel_with_page_first_direct",
                "overrides": {
                    "enable_hierarchical_cache": True,
                    "hicache_io_backend": "kernel",
                    "hicache_mem_layout": "page_first_direct",
                },
                "expected_io_backend": "direct",
                "expected_mem_layout": "page_first_direct",
            },
            {
                "name": "direct_with_page_first",
                "overrides": {
                    "enable_hierarchical_cache": True,
                    "hicache_io_backend": "direct",
                    "hicache_mem_layout": "page_first",
                },
                "expected_io_backend": "direct",
                "expected_mem_layout": "page_first_direct",
            },
            {
                "name": "mooncake_with_layer_first",
                "overrides": {
                    "enable_hierarchical_cache": True,
                    "hicache_storage_backend": "mooncake",
                    "hicache_io_backend": "direct",
                    "hicache_mem_layout": "layer_first",
                },
                "expected_io_backend": "direct",
                "expected_mem_layout": "page_first_direct",
            },
            {
                "name": "kvcr_kernel_with_layer_first",
                "overrides": {
                    "enable_hierarchical_cache": True,
                    "hicache_storage_backend": "kvcr",
                    "hicache_io_backend": "kernel",
                    "hicache_mem_layout": "layer_first",
                },
                "expected_io_backend": "kernel",
                "expected_mem_layout": "page_first",
            },
            {
                "name": "dcp_mooncake_layer_first",
                "overrides": {
                    "enable_hierarchical_cache": True,
                    "hicache_storage_backend": "mooncake",
                    "hicache_mem_layout": "layer_first",
                    "hicache_io_backend": "kernel",
                    "dcp_size": 2,
                },
                "expected_io_backend": "kernel",
                "expected_mem_layout": "layer_first",
            },
            {
                "name": "dcp_mooncake_page_first",
                "overrides": {
                    "enable_hierarchical_cache": True,
                    "hicache_storage_backend": "mooncake",
                    "hicache_mem_layout": "page_first",
                    "hicache_io_backend": "kernel",
                    "dcp_size": 2,
                },
                "expected_io_backend": "kernel",
                "expected_mem_layout": "page_first",
            },
            {
                "name": "dcp_mooncake_page_first_direct",
                "overrides": {
                    "enable_hierarchical_cache": True,
                    "hicache_storage_backend": "mooncake",
                    "hicache_mem_layout": "page_first_direct",
                    "hicache_io_backend": "direct",
                    "dcp_size": 2,
                },
                "expected_io_backend": "direct",
                "expected_mem_layout": "page_first_direct",
            },
            {
                "name": "unified_memory_with_page_first_direct",
                "overrides": {
                    "enable_hierarchical_cache": True,
                    "enable_unified_memory": True,
                    "hicache_mem_layout": "page_first_direct",
                },
                "expected_io_backend": "kernel",
                "expected_mem_layout": "page_first",
            },
            {
                "name": "unified_memory_mooncake_with_direct",
                "overrides": {
                    "enable_hierarchical_cache": True,
                    "enable_unified_memory": True,
                    "hicache_storage_backend": "mooncake",
                    "hicache_io_backend": "direct",
                    "hicache_mem_layout": "layer_first",
                },
                "expected_io_backend": "kernel",
                "expected_mem_layout": "page_first",
            },
            {
                "name": "fa3_kernel_with_explicit_decode_backend",
                "overrides": {
                    "enable_hierarchical_cache": True,
                    "hicache_io_backend": "kernel",
                    "hicache_mem_layout": "page_first",
                    "attention_backend": "triton",
                    "decode_attention_backend": "fa3",
                },
                "expected_io_backend": "kernel",
                "expected_mem_layout": "page_first",
                "expected_decode_backend": "fa3",
            },
        ]

        for case in cases:
            with self.subTest(case=case["name"]):
                args = self._make_args(**case["overrides"])
                with patch(
                    "sglang.srt.arg_groups.hicache_hook.use_mla_backend",
                    return_value=True,
                ):
                    handle_hicache(args)
                self._assert_hicache_fields(
                    args,
                    expected_io_backend=case["expected_io_backend"],
                    expected_mem_layout=case["expected_mem_layout"],
                    expected_decode_backend=case.get("expected_decode_backend"),
                )

    def test_kvcr_rejects_decode_offload_with_decode_radix_cache(self):
        # Each would build a KVCR store binding the same rank-local ports.
        base = dict(
            enable_hierarchical_cache=True,
            hicache_storage_backend="kvcr",
            disaggregation_mode="decode",
            disaggregation_decode_enable_offload_kvcache=True,
            disaggregation_decode_enable_radix_cache=True,
        )
        with self.assertRaisesRegex(ValueError, "decode radix cache"):
            handle_hicache(self._make_args(**base))

        # Accepted: offload without the decode radix cache, the radix cache
        # without offload, and other backends with both.
        for override in (
            {"disaggregation_decode_enable_radix_cache": False},
            {"disaggregation_decode_enable_offload_kvcache": False},
            {"hicache_storage_backend": "mooncake"},
        ):
            with self.subTest(override=override):
                handle_hicache(self._make_args(**{**base, **override}))

    def test_hicache_kernel_keeps_implicit_fa3_decode_backend(self):
        args = self._make_args(
            enable_hierarchical_cache=True,
            hicache_io_backend="kernel",
            attention_backend="fa3",
            decode_attention_backend=None,
        )
        handle_hicache(args)

        self.assertEqual(resolution_result(args, "hicache_io_backend"), "kernel")
        self.assertEqual(resolution_result(args, "hicache_mem_layout"), "page_first")
        self.assertIsNone(resolution_result(args, "decode_attention_backend"))

    def test_decode_offload_rejects_host_pool_retraction(self):
        args = self._make_args(
            disaggregation_mode="decode",
            disaggregation_decode_enable_offload_kvcache=True,
            hicache_storage_backend="file",
            disaggregation_decode_retraction_backup="host_pool",
        )

        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            handle_cache_compatibility(args)

    def test_decode_offload_allows_cpu_tensor_retraction(self):
        args = self._make_args(
            disaggregation_mode="decode",
            disaggregation_decode_enable_offload_kvcache=True,
            hicache_storage_backend="file",
            disaggregation_decode_retraction_backup="cpu_tensor",
        )

        handle_cache_compatibility(args)


class TestNgramExternalSamArgs(CustomTestCase):
    def _make_dummy_ngram_args(self, **overrides):
        args = ServerArgs(model_path="dummy")
        args.speculative_algorithm = "NGRAM"
        args.speculative_num_draft_tokens = 12
        args.device = "cuda"
        for key, value in overrides.items():
            setattr(args, key, value)
        return args

    def test_external_sam_budget_must_fit_draft_budget(self):
        args = self._make_dummy_ngram_args(
            speculative_num_draft_tokens=4,
            speculative_ngram_external_corpus_path="/tmp/ngram-corpus.jsonl",
            speculative_ngram_external_sam_budget=4,
        )
        with self.assertRaises(ValueError) as context:
            handle_speculative_decoding(args)
        self.assertIn("speculative_num_draft_tokens - 1", str(context.exception))

    def test_external_corpus_max_tokens_must_be_positive(self):
        args = self._make_dummy_ngram_args(
            speculative_ngram_external_corpus_path="/tmp/ngram-corpus.jsonl",
            speculative_ngram_external_sam_budget=2,
            speculative_ngram_external_corpus_max_tokens=0,
        )
        with self.assertRaises(ValueError) as context:
            handle_speculative_decoding(args)
        self.assertIn("external-corpus-max-tokens", str(context.exception))


class TestDecoupledSpecArgs(CustomTestCase):
    """Decoupled speculative-decoding CLI flags.

    These flags are auto-derived from the ``A[...]`` field metadata on
    ``ServerArgs``; a bare annotation is silently skipped by
    ``add_cli_args_from_dataclass``. This guards against the regression where
    the flags went missing (e.g. after rebasing onto the auto-gen
    ``add_cli_args``), which the direct-attribute ``PortArgs`` tests cannot
    catch because they never exercise the CLI.
    """

    def test_decoupled_spec_cli_flags_round_trip(self):
        server_args = prepare_server_args(
            [
                "--model-path",
                "dummy",
                "--decoupled-spec-role",
                "verifier",
                "--decoupled-spec-bind-endpoint",
                "ipc:///tmp/v",
                "--decoupled-spec-connect-endpoints",
                '["ipc:///tmp/d"]',
                "--decoupled-spec-rank",
                "0",
                "--spec-trace-dir",
                "/tmp/tr",
            ]
        )
        self.assertEqual(
            resolution_result(server_args, "decoupled_spec_role"), "verifier"
        )
        self.assertEqual(
            resolution_result(server_args, "decoupled_spec_bind_endpoint"),
            "ipc:///tmp/v",
        )
        self.assertEqual(
            resolution_result(server_args, "decoupled_spec_connect_endpoints"),
            ["ipc:///tmp/d"],
        )
        self.assertEqual(resolution_result(server_args, "decoupled_spec_rank"), 0)
        self.assertEqual(resolution_result(server_args, "spec_trace_dir"), "/tmp/tr")

    def test_decoupled_spec_role_rejects_invalid_choice(self):
        with self.assertRaises(SystemExit):
            prepare_server_args(
                ["--model-path", "dummy", "--decoupled-spec-role", "bogus"]
            )


class TestAdaptiveSpecArgs(CustomTestCase):
    def test_adaptive_defaults_to_config_step_when_spec_params_omitted(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump(
                {
                    "1": {"candidate_steps": [1, 3, 5]},
                    "8": {"candidate_steps": [1]},
                },
                f,
            )
            f.flush()

            args = ServerArgs(model_path="dummy")
            args.speculative_algorithm = "EAGLE"
            args.speculative_adaptive = True
            args.speculative_adaptive_config = f.name
            args.device = "cuda"
            args._model_config = SimpleNamespace(
                hf_config=SimpleNamespace(
                    architectures=["LlamaForCausalLM"],
                    get_text_config=lambda: SimpleNamespace(),
                )
            )

            handle_speculative_decoding(args)
            self.assertEqual(max_speculative_num_draft_tokens(args), 6)

        self.assertTrue(resolution_result(args, "speculative_adaptive"))
        self.assertEqual(resolution_result(args, "speculative_eagle_topk"), 1)
        self.assertEqual(resolution_result(args, "speculative_num_steps"), 3)
        self.assertEqual(resolution_result(args, "speculative_num_draft_tokens"), 4)


class TestAscendOpsArgs(CustomTestCase):
    def test_ascend_ops_rejected_by_waterfill_without_config(self):
        server_args = ServerArgs(
            model_path="dummy",
            moe_a2a_backend="ascend_ops",
            enable_waterfill=True,
        )
        with self.assertRaisesRegex(ValueError, "incompatible.*ascend_ops"):
            handle_a2a_moe(server_args)

    def test_ascend_ops_speculative_draft_requires_npu(self):
        server_args = ServerArgs(
            model_path="dummy",
            moe_a2a_backend="deepep",
            speculative_moe_a2a_backend="ascend_ops",
        )
        with self.assertRaisesRegex(ValueError, "only supported on NPU"):
            handle_a2a_moe(server_args)

    # Protects the target/draft backend invariant required by the shared
    # Ascend Ops configuration and communication groups.
    @override_platform(is_npu=True, is_cuda=False, is_hip=False, is_xpu=False)
    def test_ascend_ops_requires_matching_target_and_draft_backend(self):
        server_args = ServerArgs(
            model_path="dummy",
            moe_a2a_backend="ascend_ops",
            speculative_moe_a2a_backend="deepep",
        )
        self.assertEqual(
            resolve_ascend_ops_speculative_draft(server_args),
            {"speculative_moe_a2a_backend": "ascend_ops"},
        )

    # Protects the inverse invariant: a non-Ascend main backend cannot use
    # Ascend Ops only for the speculative draft model.
    def test_non_ascend_ops_rejects_ascend_ops_draft_backend(self):
        server_args = ServerArgs(
            model_path="dummy",
            moe_a2a_backend="deepep",
            speculative_moe_a2a_backend="ascend_ops",
        )
        with self.assertRaisesRegex(AssertionError, "cannot be ascend_ops"):
            resolve_ascend_ops_speculative_draft(server_args)


class TestWaterfillArgs(CustomTestCase):
    def test_waterfill_enforces_shared_experts_fusion(self):
        server_args = ServerArgs(
            model_path="dummy",
            moe_a2a_backend="deepep",
            enable_waterfill=True,
            disable_shared_experts_fusion=True,
        )
        # dummy-model path short-circuits __post_init__; invoke the handler directly.
        handle_a2a_moe(server_args)

        from sglang.srt.arg_groups.model_override_base import resolved_view

        self.assertTrue(server_args.disable_shared_experts_fusion)
        self.assertFalse(resolved_view(server_args).disable_shared_experts_fusion)
        self.assertTrue(resolution_result(server_args, "enforce_shared_experts_fusion"))

    def test_waterfill_overrides_moe_a2a_backend_to_deepep(self):
        server_args = ServerArgs(
            model_path="dummy",
            moe_a2a_backend="none",
            enable_waterfill=True,
        )
        # dummy-model path short-circuits __post_init__; invoke the handler directly.
        handle_a2a_moe(server_args)

        from sglang.srt.arg_groups.model_override_base import resolved_view

        self.assertEqual(server_args.moe_a2a_backend, "none")  # pristine
        self.assertEqual(resolved_view(server_args).moe_a2a_backend, "deepep")
        self.assertTrue(resolution_result(server_args, "enforce_shared_experts_fusion"))

    def test_waterfill_keeps_megamoe_backend(self):
        server_args = ServerArgs(
            model_path="dummy",
            moe_a2a_backend="megamoe",
            enable_waterfill=True,
            disable_shared_experts_fusion=True,
        )
        # dummy-model path short-circuits __post_init__; invoke the handler directly.
        handle_a2a_moe(server_args)

        from sglang.srt.arg_groups.model_override_base import resolved_view

        self.assertEqual(resolved_view(server_args).moe_a2a_backend, "megamoe")
        self.assertFalse(resolved_view(server_args).disable_shared_experts_fusion)
        self.assertTrue(resolution_result(server_args, "enforce_shared_experts_fusion"))

    def test_waterfill_supports_deepep_low_latency_mode(self):
        server_args = ServerArgs(
            model_path="dummy",
            moe_a2a_backend="deepep",
            enable_waterfill=True,
            deepep_mode="low_latency",
        )
        # dummy-model path short-circuits __post_init__; invoke the handler directly.
        handle_a2a_moe(server_args)

        self.assertEqual(resolution_result(server_args, "deepep_mode"), "low_latency")
        self.assertFalse(resolution_result(server_args, "disable_cuda_graph"))
        self.assertTrue(resolution_result(server_args, "enforce_shared_experts_fusion"))


class TestInt8KvCacheCompatibility(CustomTestCase):
    """--kv-cache-dtype int8 is the packed DSA MLA record on Ascend; anything
    else would take it as a plain one-byte cache."""

    _MLA_PREPROCESS = "sglang.srt.hardware_backend.npu.attention.mla_preprocess"

    def setUp(self):
        super().setUp()
        # Both env readers are cached per process; patch them, not the env.
        for name in ("is_fia_nz", "is_mla_preprocess_enabled"):
            p = patch(f"{self._MLA_PREPROCESS}.{name}", return_value=False)
            p.start()
            self.addCleanup(p.stop)

    def _check(
        self,
        arch="GlmMoeDsaForCausalLM",
        qk_rope_head_dim=64,
        dtype=torch.bfloat16,
        **kwargs,
    ):
        server_args = ServerArgs(model_path="dummy", kv_cache_dtype="int8", **kwargs)
        hf_config = SimpleNamespace(architectures=[arch], index_topk=2048)
        model_config = SimpleNamespace(
            hf_config=hf_config, qk_rope_head_dim=qk_rope_head_dim, dtype=dtype
        )
        with patch.object(kv_cache_hook, "model_config_of", return_value=model_config):
            handle_int8_kv_cache_compatibility(server_args)

    def test_the_launcher_pipeline_runs_the_check(self):
        model_dir = tempfile.mkdtemp(prefix="int8_kv_cache_")
        self.addCleanup(shutil.rmtree, model_dir, ignore_errors=True)
        with open(os.path.join(model_dir, "config.json"), "w") as handle:
            json.dump(
                {
                    "architectures": ["LlamaForCausalLM"],
                    "model_type": "llama",
                    "hidden_size": 64,
                    "intermediate_size": 128,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 4,
                    "num_hidden_layers": 2,
                    "vocab_size": 128,
                    "max_position_embeddings": 2048,
                },
                handle,
            )
        server_args = ServerArgs(
            model_path=model_dir, device="cuda", random_seed=42, kv_cache_dtype="int8"
        )
        with self.assertRaisesRegex(ValueError, "Ascend NPUs only"):
            server_args.resolve_once()

    def test_hisparse_rejects_int8(self):
        server_args = ServerArgs(
            model_path="dummy", enable_hisparse=True, kv_cache_dtype="int8"
        )
        with self.assertRaisesRegex(ValueError, "int8"):
            validate_hisparse_kv_cache_dtype(server_args)

    def test_only_dsa_models_on_npu_are_accepted(self):
        with override_platform(is_cuda=True, is_npu=False):
            with self.assertRaisesRegex(ValueError, "Ascend NPUs only"):
                self._check()
        with override_platform(is_npu=True):
            with self.assertRaisesRegex(ValueError, "not a DSA model"):
                self._check(arch="Qwen3ForCausalLM")
            self._check()

    def test_the_reader_rope_width_and_compute_dtype_are_required(self):
        """The packed readers accept RoPE0 and RoPE64 with a BF16 query."""
        with override_platform(is_npu=True), envs.SGLANG_NPU_USE_MLAPO.override(False):
            self._check(arch="Glm5NextForConditionalGeneration", qk_rope_head_dim=0)
            with self.assertRaisesRegex(ValueError, "qk_rope_head_dim=32"):
                self._check(qk_rope_head_dim=32)
            with self.assertRaisesRegex(ValueError, "bfloat16 model dtype"):
                self._check(dtype=torch.float16)

    def test_rope0_requires_the_regular_int8_kv_writer(self):
        with override_platform(is_npu=True), envs.SGLANG_NPU_USE_MLAPO.override(True):
            self._check()
            with self.assertRaisesRegex(ValueError, "SGLANG_NPU_USE_MLAPO"):
                self._check(arch="Glm5NextForConditionalGeneration", qk_rope_head_dim=0)

    def test_mlapo_is_accepted(self):
        """MLAProlog writes the INT8 record; it checks the projection weights
        itself once they are loaded, as it does for the FP8 record."""
        with (
            override_platform(is_npu=True),
            patch(
                f"{self._MLA_PREPROCESS}.is_mla_preprocess_enabled",
                return_value=True,
            ),
        ):
            self._check()

    def test_features_the_fp8_record_supports_are_accepted(self):
        """FIA NZ, prefill CP and the host KV pools handle the packed record
        the same way for FP8 and INT8, so int8 adds no rejection for them."""
        with (
            override_platform(is_npu=True),
            patch(f"{self._MLA_PREPROCESS}.is_fia_nz", return_value=True),
        ):
            self._check(
                attn_cp_size=2,
                enable_hierarchical_cache=True,
                disaggregation_decode_retraction_backup="host_pool",
            )


class TestPrefillOnlyDisableKvCache(unittest.TestCase):
    """Validation for --prefill-only-disable-kv-cache.

    The flag wires NoOpMHATokenToKVPool, which is only safe when:
      - the engine is in embedding mode (fa_skip_kv_cache active in FA backend),
      - chunked_prefill_size == -1 (no inter-chunk K/V reuse),
      - disable_radix_cache (radix cache otherwise indexes empty pool slots),
      - no context-parallel attention (CP writes to the pool via set_kv_buffer),
      - no HiSparse (uses a different pool family),
      - kv_cache_dtype is not nvfp4/fp4_mx_block16 (FP4 pool is a separate allocation path).
    All other configurations must be rejected before model load.
    """

    def _base_kwargs(self, **overrides):
        kwargs = dict(
            model_path="dummy",
            is_embedding=True,
            chunked_prefill_size=-1,
            disable_radix_cache=True,
            prefill_only_disable_kv_cache=True,
        )
        kwargs.update(overrides)
        return kwargs

    def _validate_prefill_only_args(self, **overrides):
        sa = ServerArgs(**self._base_kwargs(**overrides))
        validate_prefill_only_disable_kv_cache_args(sa)
        return sa

    def test_valid_minimal_config_constructs(self):
        sa = self._validate_prefill_only_args()
        self.assertTrue(resolution_result(sa, "prefill_only_disable_kv_cache"))

    def test_rejects_when_not_embedding(self):
        with self.assertRaisesRegex(ValueError, "requires --is-embedding"):
            self._validate_prefill_only_args(is_embedding=False)

    def test_rejects_when_chunked_prefill_size_not_minus_one(self):
        with self.assertRaisesRegex(ValueError, "--chunked-prefill-size=-1"):
            self._validate_prefill_only_args(chunked_prefill_size=8192)

    def test_rejects_when_radix_cache_enabled(self):
        with self.assertRaisesRegex(ValueError, "--disable-radix-cache"):
            self._validate_prefill_only_args(disable_radix_cache=False)

    def test_rejects_attn_cp_size_greater_than_one(self):
        with self.assertRaisesRegex(ValueError, "--attn-cp-size"):
            self._validate_prefill_only_args(attn_cp_size=2, tp_size=2)

    def test_rejects_prefill_context_parallel(self):
        with self.assertRaisesRegex(ValueError, "--enable-prefill-cp"):
            self._validate_prefill_only_args(
                enable_prefill_cp=True,
                cp_strategy="zigzag",
            )

    def test_rejects_hisparse(self):
        with self.assertRaisesRegex(ValueError, "--enable-hisparse"):
            self._validate_prefill_only_args(enable_hisparse=True)

    def test_rejects_fp4_kv_cache(self):
        for kv_cache_dtype in ("nvfp4", "fp4_mx_block16", "fp4_e4m3_block16"):
            with self.subTest(kv_cache_dtype=kv_cache_dtype):
                with self.assertRaisesRegex(
                    ValueError, f"={kv_cache_dtype} .*FP4 pool"
                ):
                    self._validate_prefill_only_args(kv_cache_dtype=kv_cache_dtype)

    def test_rejects_platform_registered_kv_cache_dtype(self):
        _register_platform_kv_cache_dtype(self)
        with self.assertRaisesRegex(ValueError, "platform-registered"):
            self._validate_prefill_only_args(kv_cache_dtype=_PLATFORM_KV_CACHE_DTYPE)


class TestPipelineParallelCompat(CustomTestCase):
    """Features supported with `pipeline-parallel-size > 1`."""

    @staticmethod
    def _cfg(**overrides):
        cfg = dict(
            disable_overlap_schedule=True,
            speculative_algorithm=None,
            enable_multi_layer_eagle=False,
            disaggregation_mode="prefill",
            min_free_slots_delay=None,
            scheduler_recv_interval=1,
            enable_return_routed_experts=False,
        )
        cfg.update(overrides)
        return SimpleNamespace(**cfg)

    def test_overlap_schedule_must_be_off(self):
        with self.assertRaisesRegex(AssertionError, "overlap schedule"):
            check_pipeline_parallel_compat(self._cfg(disable_overlap_schedule=False))

    def test_scheduler_recv_interval_must_be_one(self):
        with self.assertRaisesRegex(AssertionError, "--scheduler-recv-interval"):
            check_pipeline_parallel_compat(self._cfg(scheduler_recv_interval=2))

    def test_no_speculative_decoding_is_fine(self):
        check_pipeline_parallel_compat(self._cfg())

    def test_dspark_pd_prefill_does_not_require_eagle_architecture(self):
        check_pipeline_parallel_compat(self._cfg(speculative_algorithm="DSPARK"))

    def test_dspark_is_rejected_outside_pd_prefill(self):
        for mode in ("decode", "null"):
            with self.subTest(mode=mode):
                with self.assertRaisesRegex(AssertionError, "DSPARK.*prefill"):
                    check_pipeline_parallel_compat(
                        self._cfg(
                            speculative_algorithm="DSPARK", disaggregation_mode=mode
                        )
                    )

    def test_dspark_rejects_eagle_pp_relay(self):
        with patch.object(
            validation_hook.envs.SGLANG_ENABLE_PP_SPEC, "get", return_value=True
        ):
            with self.assertRaisesRegex(AssertionError, "SGLANG_ENABLE_PP_SPEC"):
                check_pipeline_parallel_compat(
                    self._cfg(speculative_algorithm="DSPARK")
                )

    def test_eagle_is_allowed_on_prefill(self):
        check_pipeline_parallel_compat(self._cfg(speculative_algorithm="EAGLE"))

    def test_eagle_is_rejected_outside_prefill(self):
        for mode in ("decode", "null"):
            with self.subTest(disaggregation_mode=mode):
                with self.assertRaisesRegex(AssertionError, "prefill nodes"):
                    check_pipeline_parallel_compat(
                        self._cfg(
                            speculative_algorithm="EAGLE", disaggregation_mode=mode
                        )
                    )

    def test_pp_spec_env_gate_allows_aggregate_and_rejects_pd(self):
        cfg = self._cfg(
            speculative_algorithm="EAGLE",
            disaggregation_mode="null",
            speculative_adaptive=False,
            attn_dp_size=1,
            ep_join_mode=None,
        )
        with patch.object(
            validation_hook.envs.SGLANG_ENABLE_PP_SPEC, "get", return_value=True
        ):
            check_pipeline_parallel_compat(cfg)
            with self.assertRaisesRegex(AssertionError, "SGLANG_ENABLE_PP_SPEC"):
                check_pipeline_parallel_compat(self._cfg(speculative_algorithm="EAGLE"))

    def test_nextn_resolves_to_eagle_and_is_allowed(self):
        """`--speculative-algorithm NEXTN` has collapsed to EAGLE by the time the
        validation hook runs, so the check only ever sees the resolved name."""
        check_pipeline_parallel_compat(self._cfg(speculative_algorithm="eagle"))

    def test_non_eagle_speculative_algorithms_are_rejected(self):
        with self.assertRaisesRegex(AssertionError, "only supports EAGLE"):
            check_pipeline_parallel_compat(self._cfg(speculative_algorithm="EAGLE3"))

    def test_multi_layer_eagle_is_rejected(self):
        with self.assertRaisesRegex(AssertionError, "only supports EAGLE"):
            check_pipeline_parallel_compat(
                self._cfg(speculative_algorithm="EAGLE", enable_multi_layer_eagle=True)
            )

    def test_min_free_slots_delay_is_rejected(self):
        with self.assertRaisesRegex(AssertionError, "min-free-slots-delay"):
            check_pipeline_parallel_compat(self._cfg(min_free_slots_delay=4))


class TestCudaGraphPrefillMaxContextResolution(CustomTestCase):
    @staticmethod
    def _make_args(max_context_size, model_context_len=4096, page_size=64):
        args = ServerArgs(
            model_path="dummy",
            page_size=page_size,
            cuda_graph_config=CudaGraphConfig(
                prefill=PhaseConfig(
                    backend=Backend.BREAKABLE,
                    max_context_size=max_context_size,
                )
            ),
        )
        args._model_config = SimpleNamespace(context_len=model_context_len)
        return args

    def test_rejects_invalid_values_during_resolution(self):
        cases = (
            (0, "positive integer"),
            (-1, "positive integer"),
            (4097, "model context length"),
        )
        for max_context_size, expected_error in cases:
            with self.subTest(max_context_size=max_context_size):
                args = self._make_args(max_context_size)
                with self.assertRaisesRegex(ValueError, expected_error):
                    finalize_cuda_graph_prefill_max_context(args)


class TestPipelineParallelPrefillCudaGraphPolicy(CustomTestCase):
    def test_pp_prefill_graph_is_opt_in(self):
        cases = (
            (set(), Backend.DISABLED),
            ({(Phase.PREFILL, "backend")}, Backend.BREAKABLE),
        )
        for locked, expected in cases:
            with self.subTest(locked=locked):
                args = ServerArgs(
                    model_path="dummy",
                    pp_size=4,
                    cuda_graph_config=CudaGraphConfig(
                        prefill=PhaseConfig(backend=Backend.BREAKABLE)
                    ),
                )
                args._cuda_graph_config_locked = locked
                apply_cuda_graph_compatibility(args)
                self.assertEqual(
                    resolution_result(args, "cuda_graph_config").prefill.backend,
                    expected,
                )

    def test_pp_prefill_capture_limit_policy(self):
        cases = (
            (4096, None, 4096),
            (32768, None, 8192),
            (32768, 16384, 16384),
        )
        for chunked_prefill_size, max_bs, expected in cases:
            with self.subTest(chunked_prefill_size=chunked_prefill_size, max_bs=max_bs):
                args = ServerArgs(
                    model_path="dummy",
                    pp_size=4,
                    chunked_prefill_size=chunked_prefill_size,
                    mem_fraction_static=0.8,
                    cuda_graph_config=CudaGraphConfig(
                        decode=PhaseConfig(backend=Backend.DISABLED, max_bs=1, bs=[1]),
                        prefill=PhaseConfig(backend=Backend.BREAKABLE, max_bs=max_bs),
                    ),
                )
                args._cuda_graph_config_locked = {(Phase.PREFILL, "backend")} | (
                    {(Phase.PREFILL, "max_bs")} if max_bs is not None else set()
                )
                with (
                    patch(
                        "sglang.srt.arg_groups.memory_hook.use_mla_backend",
                        return_value=False,
                    ),
                    patch(
                        # `handle_gpu_memory_settings` computes `gpu_mem` itself
                        # now (`get_device_memory_capacity(cfg.device)`),
                        # imported at module scope into `memory_hook` -- patch
                        # the name where it is looked up, not its origin
                        # module.
                        "sglang.srt.arg_groups.memory_hook.get_device_memory_capacity",
                        return_value=None,
                    ),
                ):
                    handle_gpu_memory_settings(args)
                prefill = resolution_result(args, "cuda_graph_config").prefill
                self.assertEqual((prefill.max_bs, prefill.bs[-1]), (expected, expected))


class TestPrefillTokenBudget(CustomTestCase):
    def test_cli_budget_covers_a_chunk_and_preserves_larger_caps(self):
        cases = (
            (None, None, 16384),
            (-1, 8192, 8192),
            (8192, None, 16384),
            (32000, None, 32000),
            (32000, 16000, 32000),
            (32000, 64000, 64000),
        )
        for chunk, cap, expected in cases:
            with self.subTest(chunk=chunk, cap=cap):
                argv = ["--model-path", "dummy"]
                if chunk is not None:
                    argv += ["--chunked-prefill-size", str(chunk)]
                if cap is not None:
                    argv += ["--max-prefill-tokens", str(cap)]
                args = prepare_server_args(argv)
                args.resolve_once()
                self.assertEqual(
                    resolution_result(args, "max_prefill_tokens"), expected
                )
                self.assertEqual(args.max_prefill_tokens, cap)

    def test_model_default_survives_chunk_expansion_and_shrink(self):
        bare = ServerArgs(model_path="dummy", chunked_prefill_size=-1)
        finalize_prefill_token_budget(bare)
        self.assertEqual(resolution_result(bare, "max_prefill_tokens"), 16384)
        args = ServerArgs(model_path="dummy", chunked_prefill_size=262144)
        declare_resolution(args, "model_default", max_prefill_tokens=131072)
        finalize_prefill_token_budget(args)
        self.assertEqual(resolution_result(args, "max_prefill_tokens"), 262144)
        declare_resolution(args, "disable_chunking", chunked_prefill_size=-1)
        finalize_prefill_token_budget(args)
        self.assertEqual(resolution_result(args, "max_prefill_tokens"), 131072)
        self.assertIsNone(args.max_prefill_tokens)

    def test_rerun_after_a_chunk_shrink_refits_to_the_raw_cap(self):
        args = ServerArgs(model_path="dummy", chunked_prefill_size=128000)
        declare_resolution(args, "attention_dp", chunked_prefill_size=32000)
        with self.assertLogs("sglang.srt.arg_groups.memory_hook", "INFO") as logs:
            finalize_prefill_token_budget(args)
        self.assertIn("from 16384 to the chunked prefill size 32000", logs.output[0])
        self.assertEqual(resolution_result(args, "max_prefill_tokens"), 32000)

        declare_resolution(args, "shrink", chunked_prefill_size=8192)
        finalize_prefill_token_budget(args)
        self.assertEqual(resolution_result(args, "max_prefill_tokens"), 16384)
        self.assertIsNone(args.max_prefill_tokens)
        decisions = len(args._resolved_overrides)
        finalize_prefill_token_budget(args)
        self.assertEqual(len(args._resolved_overrides), decisions)


class TestMlaPrefillCudaGraphDefault(CustomTestCase):
    def _resolve_prefill_max_bs(self, post_capture):
        args = ServerArgs(
            model_path="dummy",
            mem_fraction_static=0.8,
            chunked_prefill_size=16384,
            cuda_graph_config=CudaGraphConfig(prefill=PhaseConfig()),
        )
        candidate = AutoKVSizingDecision(post_capture, "test")
        with (
            patch(
                "sglang.srt.arg_groups.memory_hook.use_mla_backend",
                return_value=True,
            ),
            patch(
                "sglang.srt.arg_groups.memory_hook.get_device_memory_capacity",
                return_value=180 * 1024,
            ),
            patch(
                "sglang.srt.arg_groups.memory_hook.auto_kv_sizing_candidate",
                return_value=candidate,
            ),
        ):
            handle_gpu_memory_settings(args)
        return resolution_result(args, "cuda_graph_config").prefill.max_bs

    def test_mla_prefill_graph_caps_at_8192(self):
        self.assertEqual(self._resolve_prefill_max_bs(False), 8192)

    def test_post_capture_sizing_graphs_the_whole_chunk(self):
        self.assertEqual(self._resolve_prefill_max_bs(True), 16384)


class TestDecodeCudaGraphCeilingByMemoryTier(CustomTestCase):
    def _resolve_decode(self, gpu_mem_mb, tp_size, max_bs=None, **overrides):
        args = ServerArgs(
            model_path="dummy",
            tp_size=tp_size,
            mem_fraction_static=0.8,
            cuda_graph_config=CudaGraphConfig(decode=PhaseConfig(max_bs=max_bs)),
            **overrides,
        )
        with (
            patch(
                "sglang.srt.arg_groups.memory_hook.use_mla_backend",
                return_value=False,
            ),
            patch(
                "sglang.srt.arg_groups.memory_hook.get_device_memory_capacity",
                return_value=gpu_mem_mb,
            ),
        ):
            handle_gpu_memory_settings(args)
        return resolution_result(args, "cuda_graph_config").decode

    def test_ceiling_never_drops_as_memory_grows(self):
        """A larger GPU must not get a smaller default ceiling, or decode batches
        between the two ceilings run eager only on the larger GPU."""
        gib = (16, 24, 35, 40, 45, 48, 60, 80, 96, 192)
        ceilings = [self._resolve_decode(g * 1024, 1).max_bs for g in gib]
        self.assertEqual(ceilings, sorted(ceilings), dict(zip(gib, ceilings)))

    def test_default_ceiling_for_20_to_35_gib(self):
        cases = (
            # (reported MiB, tp_size, expected decode max_bs)
            (20 * 1024, 1, 128),
            (24 * 1024, 1, 128),  # 4090, A10
            (35 * 1024 - 1, 1, 128),
            (24 * 1024, 4, 160),
            (20 * 1024 - 1, 1, 8),  # 16 GiB tier, unchanged
        )
        for gpu_mem_mb, tp_size, expected in cases:
            with self.subTest(gpu_mem_mb=gpu_mem_mb, tp_size=tp_size):
                decode = self._resolve_decode(gpu_mem_mb, tp_size)
                self.assertEqual((decode.max_bs, decode.bs[-1]), (expected, expected))

    def test_default_ceiling_for_35_to_60_gib(self):
        cases = (
            # (reported MiB, tp_size, expected decode max_bs)
            (35 * 1024, 1, 128),
            (46068, 1, 128),  # L40S, A40
            (60 * 1024 - 1, 1, 128),
            (60 * 1024, 1, 256),
            (46068, 4, 160),
        )
        for gpu_mem_mb, tp_size, expected in cases:
            with self.subTest(gpu_mem_mb=gpu_mem_mb, tp_size=tp_size):
                decode = self._resolve_decode(gpu_mem_mb, tp_size)
                self.assertEqual((decode.max_bs, decode.bs[-1]), (expected, expected))

    def test_explicit_ceiling_is_kept(self):
        decode = self._resolve_decode(46068, 1, max_bs=64)
        self.assertEqual((decode.max_bs, decode.bs[-1]), (64, 64))

    def test_default_ceiling_is_per_rank_running_requests(self):
        # (max_running_requests, attn_dp_size, expected max_bs); tier default is 512
        for running, attn_dp, expected in ((768, 1, 768), (64, 1, 64), (1536, 8, 192)):
            decode = self._resolve_decode(
                192 * 1024, attn_dp, max_running_requests=running, attn_dp_size=attn_dp
            )
            self.assertEqual((decode.max_bs, decode.bs[-1]), (expected, expected))


class TestCudaGraphDisaggregationRoles(CustomTestCase):
    def _handled_args(self, **overrides):
        args = ServerArgs(model_path="dummy", **overrides)
        args._model_config = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["LlamaForCausalLM"]),
            is_piecewise_cuda_graph_disabled_model=False,
            is_multimodal=False,
            is_multimodal_piecewise_cuda_graph_supported=False,
        )
        with patch("sglang.srt.utils.is_cuda", return_value=True):
            handle_cuda_graph_config(args)
        return args

    def test_cuda_graph_prefill_role_defaults_disable_decode_graph(self):
        args = self._handled_args(disaggregation_mode="prefill")

        self.assertFalse(resolution_result(args, "disable_cuda_graph"))
        self.assertEqual(
            resolution_result(args, "cuda_graph_config").decode.backend,
            Backend.DISABLED,
        )
        self.assertEqual(
            resolution_result(args, "cuda_graph_config").prefill.backend,
            Backend.BREAKABLE,
        )

    def test_cuda_graph_decode_role_defaults_disable_prefill_graph(self):
        args = self._handled_args(disaggregation_mode="decode")

        self.assertEqual(
            resolution_result(args, "cuda_graph_config").prefill.backend,
            Backend.DISABLED,
        )
        self.assertNotEqual(
            resolution_result(args, "cuda_graph_config").decode.backend,
            Backend.DISABLED,
        )

    def test_cuda_graph_global_disable_still_disables_both_phases_for_all_roles(self):
        for disaggregation_mode in ("prefill", "decode", "null"):
            with self.subTest(disaggregation_mode=disaggregation_mode):
                args = self._handled_args(
                    disaggregation_mode=disaggregation_mode,
                    disable_cuda_graph=True,
                )

                self.assertEqual(
                    resolution_result(args, "cuda_graph_config").decode.backend,
                    Backend.DISABLED,
                )
                self.assertEqual(
                    resolution_result(args, "cuda_graph_config").prefill.backend,
                    Backend.DISABLED,
                )

    def test_cuda_graph_explicit_decode_backend_survives_prefill_role(self):
        args = self._handled_args(
            disaggregation_mode="prefill",
            cuda_graph_backend_decode=Backend.FULL,
        )

        self.assertEqual(
            resolution_result(args, "cuda_graph_config").decode.backend, Backend.FULL
        )
        self.assertIn((Phase.DECODE, "backend"), args._cuda_graph_config_locked)


class TestPrefillCudaGraphLoRACompatibility(CustomTestCase):
    """LoRA no longer auto-disables the breakable prefill CUDA graph; guards
    test_bcg_with_lora.py against a rule re-disabling it (vacuous pass)."""

    def _handled_args(self, **overrides):
        args = ServerArgs(model_path="dummy", **overrides)
        args._model_config = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["LlamaForCausalLM"]),
            is_piecewise_cuda_graph_disabled_model=False,
            is_multimodal=False,
            is_multimodal_piecewise_cuda_graph_supported=False,
        )
        with patch("sglang.srt.utils.is_cuda", return_value=True):
            handle_cuda_graph_config(args)
        return args

    def test_enable_lora_keeps_breakable_prefill_graph(self):
        args = self._handled_args(enable_lora=True)

        self.assertEqual(
            resolution_result(args, "cuda_graph_config").prefill.backend,
            Backend.BREAKABLE,
        )

    def test_lora_paths_keep_breakable_prefill_graph(self):
        args = self._handled_args(lora_paths=["dummy/lora-adapter"])

        self.assertEqual(
            resolution_result(args, "cuda_graph_config").prefill.backend,
            Backend.BREAKABLE,
        )


class TestBreakableCudaGraphMultimodalAllowlist(CustomTestCase):
    """The BCG "multimodal model" rule exempts archs on the BCG multimodal
    opt-in allowlist (multimodal_breakable_cuda_graph_supported_model_archs)."""

    def _handled_args(self, *, architectures, is_multimodal, allowlisted):
        args = ServerArgs(model_path="dummy")
        args._model_config = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=architectures),
            is_piecewise_cuda_graph_disabled_model=False,
            is_multimodal=is_multimodal,
            is_multimodal_piecewise_cuda_graph_supported=False,
            is_multimodal_breakable_cuda_graph_supported=allowlisted,
        )
        with patch("sglang.srt.utils.is_cuda", return_value=True):
            handle_cuda_graph_config(args)
        return args

    def test_multimodal_arch_disables_prefill_breakable(self):
        args = self._handled_args(
            architectures=["Qwen2_5_VLForConditionalGeneration"],
            is_multimodal=True,
            allowlisted=False,
        )
        self.assertEqual(
            resolution_result(args, "cuda_graph_config").prefill.backend,
            Backend.DISABLED,
        )

    def test_allowlisted_multimodal_arch_keeps_prefill_breakable(self):
        args = self._handled_args(
            architectures=["Qwen3_5MoeForConditionalGeneration"],
            is_multimodal=True,
            allowlisted=True,
        )
        self.assertEqual(
            resolution_result(args, "cuda_graph_config").prefill.backend,
            Backend.BREAKABLE,
        )

    def test_allowlist_membership(self):
        from sglang.srt.configs.model_config import (
            is_multimodal_breakable_cuda_graph_supported,
        )

        for arch in (
            "BailingMoeV3VLForConditionalGeneration",
            "Qwen3_5MoeForConditionalGeneration",
            "Qwen3_5ForConditionalGeneration",
            "Qwen3VLForConditionalGeneration",
            "Qwen3VLMoeForConditionalGeneration",
            "Gemma4ForConditionalGeneration",
            "Gemma4UnifiedForConditionalGeneration",
        ):
            with self.subTest(arch=arch):
                self.assertTrue(is_multimodal_breakable_cuda_graph_supported([arch]))
        self.assertFalse(
            is_multimodal_breakable_cuda_graph_supported(
                ["Qwen2_5_VLForConditionalGeneration"]
            )
        )


class TestSamplingBackendTokenOracleEnvGate(CustomTestCase):
    """The 'token_oracle' choice is gated on SGLANG_KV_CANARY_ENABLE_TOKEN_ORACLE.

    The choice set is finalized when CLI arguments are registered, so each
    parser must reflect the environment at construction time.
    """

    def test_token_oracle_rejected_when_env_disabled(self):
        with patch.dict(os.environ, {"SGLANG_KV_CANARY_ENABLE_TOKEN_ORACLE": "0"}):
            with self.assertRaises(SystemExit):
                server_args_module.prepare_server_args(
                    [
                        "--model-path",
                        DEFAULT_SMALL_MODEL_NAME_FOR_TEST_QWEN,
                        "--sampling-backend",
                        "token_oracle",
                    ]
                )

    def test_token_oracle_accepted_when_env_enabled(self):
        with patch.dict(os.environ, {"SGLANG_KV_CANARY_ENABLE_TOKEN_ORACLE": "1"}):
            parsed = server_args_module.prepare_server_args(
                [
                    "--model-path",
                    DEFAULT_SMALL_MODEL_NAME_FOR_TEST_QWEN,
                    "--sampling-backend",
                    "token_oracle",
                    # Explicit device so ServerArgs.__post_init__ does not call
                    # get_device() (fails on CPU-only CI runners) and does not run
                    # _handle_cpu_backends (which would override sampling_backend
                    # to "pytorch", masking what we want to verify).
                    "--device",
                    "cuda",
                ]
            )
        self.assertEqual(parsed.sampling_backend, "token_oracle")

    def test_gate_is_recomputed_for_each_parser(self):
        with patch.dict(os.environ, {"SGLANG_KV_CANARY_ENABLE_TOKEN_ORACLE": "1"}):
            enabled_parser = argparse.ArgumentParser()
            ServerArgs.add_cli_args(enabled_parser)

        with patch.dict(os.environ, {"SGLANG_KV_CANARY_ENABLE_TOKEN_ORACLE": "0"}):
            disabled_parser = argparse.ArgumentParser()
            ServerArgs.add_cli_args(disabled_parser)

        enabled_action = next(
            action
            for action in enabled_parser._actions
            if action.dest == "sampling_backend"
        )
        disabled_action = next(
            action
            for action in disabled_parser._actions
            if action.dest == "sampling_backend"
        )
        self.assertIn("token_oracle", enabled_action.choices)
        self.assertNotIn("token_oracle", disabled_action.choices)


class TestDeepEPv2Args(CustomTestCase):
    """DeepEP v2 server-argument resolution and validation."""

    def _args(self, **overrides):
        server_args = ServerArgs(model_path="dummy", moe_a2a_backend="deepep_v2")
        server_args._model_config = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["DeepseekV4ForCausalLM"])
        )
        # The dummy path does not initialize phase configs.
        server_args.cuda_graph_config = CudaGraphConfig(
            decode=PhaseConfig(backend=Backend.FULL, max_bs=512),
            prefill=PhaseConfig(backend=Backend.FULL, max_bs=512),
        )
        server_args._resolved_overrides = []
        valid = {f.name for f in msgspec.structs.fields(ServerArgs)}
        for key, value in overrides.items():
            # Reject stale field names before setattr silently accepts them.
            assert key in valid, f"{key} is not a ServerArgs field"
            setattr(server_args, key, value)
        return server_args

    def test_validated_architectures_allowed(self):
        for architecture in (
            "DeepseekV3ForCausalLM",
            "DeepseekV4ForCausalLM",
            "Qwen3MoeForCausalLM",
            "Glm5NextForConditionalGeneration",
            "MiMoV2ForCausalLM",
            "MiMoV2FlashForCausalLM",
        ):
            args = self._args(moe_runner_backend="deep_gemm")
            args._model_config.hf_config.architectures = [architecture]
            handle_a2a_moe(args)

    def test_unvalidated_and_missing_architectures_rejected(self):
        for architectures in (
            ["Qwen2MoeForCausalLM"],
            ["Qwen3_5MoeForCausalLM"],
            [],
            None,
        ):
            args = self._args(moe_runner_backend="deep_gemm")
            args._model_config.hf_config.architectures = architectures
            with self.assertRaisesRegex(ValueError, "not validated"):
                handle_a2a_moe(args)

    def test_instance_connector_rejected(self):
        args = self._args(
            model_path="instance://worker/model",
            moe_runner_backend="deep_gemm",
        )
        with self.assertRaisesRegex(ValueError, "instance connector"):
            handle_a2a_moe(args)

    def test_direct_mode_warns_across_nodes(self):
        args = self._args(moe_runner_backend="deep_gemm", nnodes=2)
        with self.assertLogs("sglang.srt.arg_groups.moe_hook", level="WARNING") as logs:
            handle_a2a_moe(args)
        self.assertTrue(any("one NVLink domain" in message for message in logs.output))
        handle_a2a_moe(
            self._args(
                moe_runner_backend="deep_gemm", nnodes=2, deepep_v2_mode="hybrid"
            )
        )

    def test_deterministic_inference_accepted(self):
        args = self._args(
            moe_runner_backend="deep_gemm",
            enable_deterministic_inference=True,
        )
        handle_a2a_moe(args)

    def test_rl_on_policy_deterministic_inference_accepted(self):
        args = self._args(
            moe_runner_backend="deep_gemm",
            rl_on_policy_target="fsdp",
        )
        args._model_config.hf_config.architectures = ["Qwen3MoeForCausalLM"]
        # On SM100 and SM120 the deterministic attention fallback reads the
        # attention arch and head dims to choose between flashinfer and triton.
        model_config = args._model_config
        model_config.attention_arch = AttentionArch.MHA
        model_config.head_dim = model_config.v_head_dim = 128
        model_config.swa_head_dim = model_config.swa_v_head_dim = 128
        with (
            envs.SGLANG_VLM_CACHE_SIZE_MB.override(envs.SGLANG_VLM_CACHE_SIZE_MB.get()),
            envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.override(
                envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get()
            ),
        ):
            handle_deterministic_inference(args)
        handle_a2a_moe(args)

    def test_deterministic_inference_does_not_affect_legacy_deepep(self):
        args = self._args(
            moe_a2a_backend="deepep",
            moe_runner_backend="deep_gemm",
            enable_deterministic_inference=True,
        )
        handle_a2a_moe(args)

    def test_runner_restored_by_declaration_fails_fast(self):
        # Validate the declaration-resolved runner rather than the raw field.
        args = self._args(moe_runner_backend="auto")
        args._resolved_overrides = [
            ("test_mxfp8", {"moe_runner_backend": "flashinfer_trtllm"})
        ]
        with self.assertRaises(ValueError):
            handle_a2a_moe(args)

    def test_declarations_resolve_ep_size_and_fusion(self):
        from sglang.srt.arg_groups.model_override_base import resolved_view

        args = self._args(moe_runner_backend="auto", tp_size=2)
        handle_a2a_moe(args)
        self.assertEqual(resolved_view(args).ep_size, args.tp_size)
        self.assertTrue(resolved_view(args).disable_shared_experts_fusion)

    def test_auto_runner_defaults_to_deep_gemm(self):
        from sglang.srt.arg_groups.model_override_base import resolved_view

        args = self._args(moe_runner_backend="auto")
        handle_a2a_moe(args)
        self.assertEqual(resolved_view(args).moe_runner_backend, "deep_gemm")

    def test_unsupported_runner_rejected(self):
        args = self._args(moe_runner_backend="flashinfer_trtllm")
        with self.assertRaises(ValueError):
            handle_a2a_moe(args)

    def test_triton_runner_rejected(self):
        args = self._args(moe_runner_backend="triton")
        with self.assertRaises(ValueError):
            handle_a2a_moe(args)

    def test_decode_graph_stays_enabled_in_both_comm_modes(self):
        for mode in ("direct", "hybrid"):
            args = self._args(moe_runner_backend="deep_gemm", deepep_v2_mode=mode)
            handle_a2a_moe(args)
            declared = resolution_result(args, "cuda_graph_config")
            self.assertEqual(declared.decode.backend, Backend.FULL)
            self.assertEqual(declared.prefill.backend, Backend.DISABLED)

    def test_two_batch_overlap_rejected(self):
        args = self._args(moe_runner_backend="deep_gemm", enable_two_batch_overlap=True)
        with self.assertRaises(ValueError):
            handle_a2a_moe(args)

    def test_speculative_draft_backend_rejected(self):
        for main_backend in ("none", "deepep", "deepep_v2"):
            args = self._args(
                moe_a2a_backend=main_backend,
                moe_runner_backend="deep_gemm",
                speculative_moe_a2a_backend="deepep_v2",
            )
            with self.assertRaisesRegex(ValueError, "speculative draft backend"):
                validate_deepep_v2_speculative_draft(args)

    def test_inherited_speculative_draft_backend_rejected(self):
        args = self._args(
            moe_runner_backend="deep_gemm",
            speculative_algorithm="EAGLE",
        )
        with self.assertRaisesRegex(ValueError, "speculative draft backend"):
            validate_deepep_v2_speculative_draft(args)

    def test_ngram_does_not_inherit_a_draft_backend(self):
        args = self._args(
            moe_runner_backend="deep_gemm",
            speculative_algorithm="NGRAM",
        )
        validate_deepep_v2_speculative_draft(args)

    def test_explicit_legacy_speculative_backend_allowed(self):
        args = self._args(
            moe_runner_backend="deep_gemm",
            speculative_algorithm="EAGLE",
            speculative_moe_a2a_backend="deepep",
        )
        validate_deepep_v2_speculative_draft(args)

    def test_resolved_legacy_speculative_backend_allowed(self):
        args = self._args(
            moe_runner_backend="deep_gemm",
            speculative_algorithm="EAGLE",
        )
        args._resolved_overrides = [
            (
                "test_speculative_backend",
                {"speculative_moe_a2a_backend": "deepep"},
            )
        ]
        validate_deepep_v2_speculative_draft(args)

    def test_prefill_chunk_exceeding_cap_rejected(self):
        args = self._args(moe_runner_backend="deep_gemm", chunked_prefill_size=2048)
        with envs.SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(1024):
            with self.assertRaisesRegex(ValueError, "NUM_MAX_DISPATCH_TOKENS_PER_RANK"):
                validate_deepep_v2_dispatch_token_budget(args)

    def test_prefill_chunk_at_cap_boundary_accepted(self):
        args = self._args(moe_runner_backend="deep_gemm", chunked_prefill_size=1024)
        with envs.SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(1024):
            validate_deepep_v2_dispatch_token_budget(args)

    def test_dynamic_chunking_probe_is_included(self):
        args = self._args(
            chunked_prefill_size=1024,
            max_prefill_tokens=1024,
            enable_dynamic_chunking=True,
            pp_size=2,
            disaggregation_mode="prefill",
        )
        with envs.SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(1024):
            with self.assertRaisesRegex(ValueError, "required=1280"):
                validate_deepep_v2_dispatch_token_budget(args)

    def test_prefill_budget_divides_by_scatter_ranks(self):
        # Budget divides by tp_size // attn_dp_size; dp=2 -> 2048/(16/2)=256.
        # Pin the exact required value: a looser cap would pass for a wrong divisor.
        args = self._args(
            chunked_prefill_size=2048,
            tp_size=16,
            attn_dp_size=2,
            max_running_requests=16,
        )
        with envs.SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(255):
            with self.assertRaisesRegex(ValueError, "required=256"):
                validate_deepep_v2_dispatch_token_budget(args)
        with envs.SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(256):
            validate_deepep_v2_dispatch_token_budget(args)

    def test_prefill_budget_divides_under_pure_tp(self):
        # Pure TP still scatters the dispatch input across all tp_size ranks, so
        # the budget divides by tp_size: 2048/16=128, cap 127 must raise.
        args = self._args(
            chunked_prefill_size=2048,
            tp_size=16,
            attn_dp_size=1,
            max_running_requests=16,
        )
        with envs.SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(127):
            with self.assertRaisesRegex(ValueError, "required=128"):
                validate_deepep_v2_dispatch_token_budget(args)
        with envs.SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(128):
            validate_deepep_v2_dispatch_token_budget(args)

    def test_prefill_budget_model_policy_receives_undivided_ceiling(self):
        # A registered policy owns the whole per-rank computation, so it gets
        # the prefill-buffer ceiling, not the generic scatter quotient.
        from sglang.srt.configs import moe_model_registry

        seen = []

        def prefill_dispatch_tokens(cfg, tokens):
            seen.append(tokens)
            return -(-tokens // (cfg.tp_size // cfg.attn_dp_size))

        moe_model_registry.register_deepep_v2_model(
            "TestPrefillPolicyMoe", prefill_dispatch_tokens=prefill_dispatch_tokens
        )
        self.addCleanup(
            moe_model_registry._DEEPEP_V2_MODELS.pop, "TestPrefillPolicyMoe"
        )
        args = self._args(
            chunked_prefill_size=2048,
            tp_size=16,
            attn_dp_size=2,
            max_running_requests=16,
        )
        args._model_config.hf_config.architectures = ["TestPrefillPolicyMoe"]
        with envs.SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(255):
            with self.assertRaisesRegex(ValueError, "required=256"):
                validate_deepep_v2_dispatch_token_budget(args)
        self.assertEqual(seen, [2048])

    def test_disabled_chunking_uses_max_prefill_tokens(self):
        for disabled in (None, 0, -1):
            args = self._args(
                chunked_prefill_size=disabled,
                max_prefill_tokens=1024,
                disaggregation_mode="prefill",
            )
            with envs.SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(128):
                with self.assertRaisesRegex(ValueError, "required=1024"):
                    validate_deepep_v2_dispatch_token_budget(args)

    def test_decode_role_skips_prefill_capacity(self):
        args = self._args(
            chunked_prefill_size=4096,
            disaggregation_mode="decode",
            max_running_requests=32,
            dp_size=1,
        )
        with envs.SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(128):
            validate_deepep_v2_dispatch_token_budget(args)

    def test_decode_graph_capacity_boundaries(self):
        for max_bs, raises in ((128, False), (129, True)):
            args = self._args(
                disaggregation_mode="decode",
                max_running_requests=None,
            )
            args.cuda_graph_config.decode.max_bs = max_bs
            with envs.SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(128):
                if raises:
                    with self.assertRaisesRegex(ValueError, "decode CUDA graph"):
                        validate_deepep_v2_dispatch_token_budget(args)
                else:
                    validate_deepep_v2_dispatch_token_budget(args)

    def test_dp_attention_divides_max_running_requests_per_rank(self):
        args = self._args(
            disaggregation_mode="decode",
            max_running_requests=256,
            tp_size=8,
            attn_dp_size=8,
        )
        with envs.SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(128):
            validate_deepep_v2_dispatch_token_budget(args)

    def test_tp_only_max_running_requests_is_not_divided(self):
        args = self._args(
            disaggregation_mode="decode",
            max_running_requests=256,
            tp_size=8,
            dp_size=1,
        )
        with envs.SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(128):
            with self.assertRaisesRegex(ValueError, "decode CUDA graph"):
                validate_deepep_v2_dispatch_token_budget(args)

    def test_memory_derived_eager_pool_remains_runtime_validated(self):
        args = self._args(
            disaggregation_mode="decode",
            max_running_requests=None,
        )
        args.cuda_graph_config.decode.backend = Backend.DISABLED
        with envs.SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(1):
            validate_deepep_v2_dispatch_token_budget(args)

    def test_speculative_decode_width_is_included(self):
        args = self._args(
            disaggregation_mode="decode",
            speculative_algorithm="EAGLE",
            speculative_num_draft_tokens=8,
            max_running_requests=256,
            attn_dp_size=8,
        )
        with envs.SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(128):
            with self.assertRaisesRegex(ValueError, "tokens/request=8"):
                validate_deepep_v2_dispatch_token_budget(args)

    def test_adaptive_speculative_uses_widest_candidate(self):
        args = self._args(
            disaggregation_mode="decode",
            speculative_algorithm="EAGLE",
            speculative_num_draft_tokens=4,
            speculative_adaptive=True,
            max_running_requests=128,
            attn_dp_size=8,
        )
        with patch(
            "sglang.srt.arg_groups.moe_hook.max_speculative_num_draft_tokens",
            return_value=16,
        ):
            with envs.SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(128):
                with self.assertRaisesRegex(ValueError, "tokens/request=16"):
                    validate_deepep_v2_dispatch_token_budget(args)

    def test_prefill_role_skips_decode_capacity(self):
        args = self._args(
            disaggregation_mode="prefill",
            chunked_prefill_size=64,
            max_running_requests=8192,
        )
        with envs.SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(128):
            validate_deepep_v2_dispatch_token_budget(args)

    def test_other_backend_skips_capacity_validation(self):
        args = self._args(
            moe_a2a_backend="deepep",
            chunked_prefill_size=4096,
            max_running_requests=4096,
        )
        with envs.SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(1):
            validate_deepep_v2_dispatch_token_budget(args)

    def test_capacity_validation_uses_resolved_backend(self):
        args = self._args(chunked_prefill_size=4096)
        args._resolved_overrides = [("test", {"moe_a2a_backend": "deepep"})]
        with envs.SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(1):
            validate_deepep_v2_dispatch_token_budget(args)


class TestHandleCrashDumpEnv(CustomTestCase):
    _COREDUMP_ENV_KEYS = (
        "CUDA_ENABLE_COREDUMP_ON_EXCEPTION",
        "CUDA_ENABLE_USER_TRIGGERED_COREDUMP",
        "CUDA_COREDUMP_SHOW_PROGRESS",
        "CUDA_COREDUMP_GENERATION_FLAGS",
        "CUDA_COREDUMP_FILE",
        "CUDA_COREDUMP_PIPE",
    )

    def _run_handler(self, crash_dump_folder, preset_env=None):
        server_args = ServerArgs(model_path="dummy")
        server_args.crash_dump_folder = crash_dump_folder
        with patch.dict(os.environ, preset_env or {}):
            for key in self._COREDUMP_ENV_KEYS:
                if key not in (preset_env or {}):
                    os.environ.pop(key, None)
            handle_crash_dump_env(server_args)

    def test_creates_coredump_dir_when_auto_set(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._run_handler(tmp)
            self.assertTrue(
                os.path.isdir(os.path.join(tmp, socket.gethostname())),
                "coredump dir not created for auto-set CUDA_COREDUMP_FILE",
            )

    def test_creates_coredump_dir_when_env_preset(self):
        # Regression test: when CUDA_COREDUMP_FILE is preset, the coredump
        # directory must still be created up front.
        with tempfile.TemporaryDirectory() as tmp:
            preset_dir = os.path.join(tmp, "preset-location")
            self._run_handler(
                tmp,
                preset_env={"CUDA_COREDUMP_FILE": f"{preset_dir}/%h/core.cuda.%t.%p"},
            )
            self.assertTrue(
                os.path.isdir(os.path.join(preset_dir, socket.gethostname())),
                "coredump dir not created for preset CUDA_COREDUMP_FILE",
            )


class TestGrpcServerArgs(CustomTestCase):
    """Native gRPC is enabled by --grpc-port (or SGLANG_GRPC_PORT), which only
    the Rust server serves; --grpc-mode serves the encoder over gRPC.

    The gRPC setup lives in `serving_hook.handle_grpc_args`, which
    __post_init__ skips for dummy models, so these tests build a dummy
    ServerArgs and invoke that handler directly (mirroring the real flow for a
    concrete model path).
    """

    @staticmethod
    def _args(**kwargs):
        return ServerArgs(model_path="dummy", **kwargs)

    def test_http_only_high_port_does_not_derive_grpc_port(self):
        sa = self._args(port=56000)
        handle_grpc_args(sa)
        self.assertIsNone(resolution_result(sa, "grpc_port"))

    def test_grpc_port_requires_the_rust_server(self):
        with self.assertRaisesRegex(ValueError, "SGLANG_RUST_SERVER=1"):
            handle_grpc_args(self._args(grpc_port=50051))
        sa = self._args(grpc_port=50051)
        with envs.SGLANG_RUST_SERVER.override(True):
            handle_grpc_args(sa)
        self.assertEqual(resolution_result(sa, "grpc_port"), 50051)

    def test_env_grpc_port_enables_native(self):
        sa = self._args(port=30000)
        with (
            envs.SGLANG_GRPC_PORT.override(45000),
            envs.SGLANG_RUST_SERVER.override(True),
        ):
            handle_grpc_args(sa)
        self.assertEqual(resolution_result(sa, "grpc_port"), 45000)

    @staticmethod
    def _sidecar_parser():
        parser = server_args_module.argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        return parser

    def test_sidecar_builds_loopback_grpc_endpoints(self):
        self.assertEqual(
            build_sidecar_endpoint("0.0.0.0", 50051),
            "http://127.0.0.1:50051",
        )
        self.assertEqual(
            build_sidecar_endpoint("::", 50051),
            "http://[::1]:50051",
        )
        self.assertEqual(
            build_sidecar_endpoint("[::]", 50051),
            "http://[::1]:50051",
        )

    def test_sidecar_args_parse_as_exact_json_argv(self):
        argv = ["--flag", "value"]
        parsed = self._sidecar_parser().parse_args(
            ["--model-path", "dummy", "--sidecar-args", json.dumps(argv)]
        )
        self.assertEqual(parsed.sidecar_args, argv)

    def test_start_sidecar_passes_endpoint_and_provider_argv_separately(self):
        from sglang.srt.runtime_context import get_context as get_context_for_config

        server_args = SimpleNamespace(
            sidecar="example.sidecar",
            sidecar_args=[
                "--sidecar-shutdown-timeout",
                "42",
                "--grpc-connections",
                "2",
            ],
            host="127.0.0.1",
        )
        # Every value the sidecar reads is resolved config, so the case states
        # them all through the context rather than half here and half in a
        # stand-in the readers no longer consult.
        override = get_context_for_config().override_server_args(
            grpc_port=50051,
            sidecar="example.sidecar",
            sidecar_args=[
                "--sidecar-shutdown-timeout",
                "42",
                "--grpc-connections",
                "2",
            ],
            host="127.0.0.1",
        )
        override.install()
        self.addCleanup(override.restore)
        with (
            patch("sglang.srt.entrypoints.sidecar.mp.get_context") as get_context,
            patch("sglang.srt.entrypoints.sidecar.Sidecar") as sidecar_class,
        ):
            start_sidecar()

        process_kwargs = get_context.return_value.Process.call_args.kwargs
        self.assertEqual(process_kwargs["name"], "sglang_sidecar_example.sidecar")
        self.assertEqual(process_kwargs["target"], _run_sidecar)
        self.assertEqual(
            process_kwargs["args"],
            (
                "example.sidecar",
                ["--grpc-connections", "2"],
                "http://127.0.0.1:50051",
            ),
        )
        sidecar_class.assert_called_once_with(
            get_context.return_value.Process.return_value,
            "example.sidecar",
            shutdown_timeout=42.0,
        )

    def test_sidecar_requires_native_grpc(self):
        sa = self._args(sidecar="example.sidecar")
        with self.assertRaisesRegex(ValueError, "requires --grpc-port"):
            handle_grpc_args(sa)

    def test_sidecar_rejects_empty_value(self):
        sa = self._args(sidecar="", grpc_port=50051)
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            handle_grpc_args(sa)

    def test_sidecar_runs_under_rust_server_with_native_grpc(self):
        with envs.SGLANG_RUST_SERVER.override(True):
            with self.assertRaisesRegex(ValueError, "requires --grpc-port"):
                handle_grpc_args(self._args(sidecar="example.sidecar"))
            sa = self._args(sidecar="example.sidecar", grpc_port=50051)
            handle_grpc_args(sa)
        self.assertEqual(resolution_result(sa, "grpc_port"), 50051)

    def test_sigterm_stops_the_rust_server_sidecar_then_passes_it_on(self):
        """SIGTERM stops the sidecar once, even when stopping fails, and then
        still reaches the launcher: its previous handler, or the default action
        (and an exit when PID 1 drops the re-raise)."""
        override = get_context().override_server_args(
            host="127.0.0.1", grpc_port=50051, sidecar="example.sidecar"
        )
        override.install()
        self.addCleanup(override.restore)
        self.addCleanup(signal.signal, signal.SIGTERM, signal.getsignal(signal.SIGTERM))
        for chained, stop_fails in ((False, False), (True, False), (True, True)):
            with self.subTest(chained=chained, stop_fails=stop_fails):
                events = MagicMock()
                if stop_fails:
                    events.sidecar.stop.side_effect = RuntimeError("stop failed")

                # signal.signal rejects a MagicMock, so wrap it.
                def previous_handler(signum, frame):
                    events.previous(signum)

                previous = previous_handler if chained else signal.SIG_DFL
                signal.signal(signal.SIGTERM, previous)
                try:
                    with (
                        patch(
                            "sglang.srt.entrypoints.sidecar.start_sidecar",
                            return_value=events.sidecar,
                        ),
                        # A mocked kill is dropped, as it is for PID 1.
                        patch("sglang.srt.entrypoints.sidecar.os.kill", events.kill),
                        rust_server_sidecar(True),
                    ):
                        signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
                except SystemExit as e:
                    events.exited(e.code)

                forwarded = (
                    [call.previous(signal.SIGTERM)]
                    if chained
                    else [
                        call.kill(os.getpid(), signal.SIGTERM),
                        call.exited(128 + signal.SIGTERM),
                    ]
                )
                self.assertEqual(events.mock_calls, [call.sidecar.stop(), *forwarded])
                self.assertIs(signal.getsignal(signal.SIGTERM), previous)

    def test_sidecar_sets_endpoint_env_before_import_and_calls_main(self):
        main = MagicMock()

        def import_module(module_name):
            self.assertEqual(module_name, "example.sidecar")
            self.assertEqual(
                os.environ[SGLANG_GRPC_ENDPOINT_ENV],
                "http://127.0.0.1:50051",
            )
            self.assertEqual(os.environ["DYN_NAMESPACE"], "pluh")
            return SimpleNamespace(main=main)

        with (
            patch.dict(
                os.environ,
                {
                    SGLANG_GRPC_ENDPOINT_ENV: "http://stale.example:1",
                    "DYN_NAMESPACE": "pluh",
                },
            ),
            patch("sglang.srt.entrypoints.sidecar.kill_itself_when_parent_died"),
            patch(
                "sglang.srt.entrypoints.sidecar.importlib.import_module",
                side_effect=import_module,
            ),
        ):
            _run_sidecar(
                "example.sidecar",
                ["--provider-flag", "value"],
                "http://127.0.0.1:50051",
            )

        main.assert_called_once_with(["--provider-flag", "value"])

    def test_rust_server_grpc_accepts_multi_tokenizer(self):
        sa = self._args(grpc_port=40000, tokenizer_worker_num=4)
        with envs.SGLANG_RUST_SERVER.override(True):
            handle_grpc_args(sa)

    def test_native_grpc_rejects_http_auth(self):
        sa = self._args(grpc_port=40000, api_key="secret")
        with self.assertRaises(ValueError):
            handle_grpc_args(sa)

    def test_native_grpc_rejects_admin_key_from_env(self):
        sa = self._args(grpc_port=40000)
        with envs.SGLANG_ADMIN_API_KEY.override("secret"):
            handle_admin_api_key_env(sa)
        with self.assertRaisesRegex(ValueError, "SGLANG_ADMIN_API_KEY"):
            handle_grpc_args(sa)

    def test_grpc_response_timeout(self):
        parser = self._sidecar_parser()
        for value in (300, 1800, 0, -1):
            with self.subTest(timeout=value):
                argv = ["--model-path", "dummy", "--grpc-port", "50051"]
                if value != 300:
                    argv += ["--grpc-response-timeout-secs", str(value)]
                sa = ServerArgs.from_cli_args(parser.parse_args(argv))
                if value <= 0:
                    with self.assertRaisesRegex(
                        ValueError, "grpc-response-timeout-secs"
                    ):
                        handle_grpc_args(sa)
                else:
                    with envs.SGLANG_RUST_SERVER.override(True):
                        handle_grpc_args(sa)
                    self.assertEqual(
                        resolution_result(sa, "grpc_response_timeout_secs"), value
                    )


class TestTwoBatchOverlapBackend(CustomTestCase):
    """Non-EP DP two-batch-overlap backend requirement.

    With no EP a2a backend (moe_a2a_backend='none'), --enable-two-batch-overlap
    is only valid on the DeepSeek-V4 non-EP DP TP-MoE path (overlapping the DP
    all_gatherv / reduce_scatterv with the other ubatch's compute), which
    requires attention DP (--attn-dp-size). This replaced the removed opt-in
    SGLANG_ENABLE_DP_TBO env: enabling DP TBO now needs no extra flag.

    dummy-model short-circuits __post_init__, so the guard handler is invoked
    directly (same pattern as TestWaterfillArgs)."""

    def _args(self, **overrides):
        args = ServerArgs(model_path="dummy")
        args.enable_two_batch_overlap = True
        args.moe_a2a_backend = "none"
        for key, value in overrides.items():
            setattr(args, key, value)
        return args

    def test_no_a2a_without_dp_attention_raises(self):
        args = self._args()
        with self.assertRaisesRegex(ValueError, "attn-dp-size"):
            check_two_batch_overlap(args)

    def test_no_a2a_with_dp_attention_ok(self):
        # DP TBO path is valid: --attn-dp-size + --enable-two-batch-overlap
        # with a2a backend 'none' must NOT raise (no SGLANG_ENABLE_DP_TBO needed).
        args = self._args(attn_dp_size=2)
        check_two_batch_overlap(args)

    def test_ep_a2a_backend_ok_without_dp_attention(self):
        # EP a2a path (e.g. deepep) overlaps dispatch/combine; the guard does not
        # require dp-attention there.
        args = self._args(moe_a2a_backend="deepep")
        check_two_batch_overlap(args)


class TestIntelXpuLoRABackend(CustomTestCase):
    def test_registered_backend_is_selectable_from_cli(self):
        self.assertIn("intel_xpu", LORA_SUPPORTED_BACKENDS)
        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        args = parser.parse_args(
            ["--model-path", "dummy-model", "--lora-backend", "intel_xpu"]
        )
        self.assertEqual(args.lora_backend, "intel_xpu")

    def test_rejected_off_xpu(self):
        with self.assertRaisesRegex(ValueError, "requires --device xpu"):
            validate_device_lora_backend(lora_backend="intel_xpu", device="cuda")

    def test_accepted_on_xpu(self):
        validate_device_lora_backend(lora_backend="intel_xpu", device="xpu")


class TestKvCacheShardingCompatibility(CustomTestCase):
    def _args(self, **overrides):
        model_config = overrides.pop("model_config", None)
        args = ServerArgs(
            model_path="dummy",
            enable_kv_cache_sharding=True,
            disaggregation_mode="prefill",
        )
        for key, value in overrides.items():
            setattr(args, key, value)
        args._model_config = model_config or SimpleNamespace(
            is_encoder_decoder=False,
            attention_chunk_size=None,
            attention_arch=AttentionArch.MHA,
            hf_config=SimpleNamespace(architectures=["LlamaForCausalLM"]),
        )
        return args

    def _rounding_args(self, *, raw_mem_fraction, resolved_mem_fraction):
        args = self._args(
            tp_size=2,
            page_size=64,
            chunked_prefill_size=2050,
            attention_backend="fa3",
            disaggregation_transfer_backend="mooncake",
            mem_fraction_static=resolved_mem_fraction,
            cuda_graph_config=CudaGraphConfig(
                prefill=PhaseConfig(backend=Backend.DISABLED)
            ),
        )
        args._model_config = SimpleNamespace(
            is_encoder_decoder=False,
            attention_chunk_size=None,
            attention_arch=AttentionArch.MLA,
            hf_config=SimpleNamespace(architectures=["LlamaForCausalLM"]),
        )
        args._raw_input = {"mem_fraction_static": raw_mem_fraction}
        args._resolved_overrides = [
            (
                "_handle_gpu_memory_settings",
                {"mem_fraction_static": resolved_mem_fraction},
            )
        ]
        return args

    def test_launch_keeps_the_general_backend_default(self):
        for sharded in (True, False):
            with self.subTest(sharded=sharded):
                args = self._rounding_args(
                    raw_mem_fraction=0.8, resolved_mem_fraction=0.8
                )
                args.enable_kv_cache_sharding = sharded
                with (
                    patch.dict(os.environ),
                    envs.SGLANG_DISAGG_STAGING_BUFFER.override(False),
                ):
                    envs.SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND.clear()
                    handle_kv_cache_sharding(args, 80 * 1024)
                    self.assertFalse(
                        envs.SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND.is_set()
                    )

    def test_encoder_decoder_is_rejected_before_backend_setup(self):
        args = self._args(model_config=SimpleNamespace(is_encoder_decoder=True))

        with self.assertRaisesRegex(ValueError, "does not support encoder-decoder"):
            handle_kv_cache_sharding(args)

    def test_trtllm_mla_accepts_plain_tp_with_chunked_prefix_cache(self):
        args = self._rounding_args(raw_mem_fraction=0.8, resolved_mem_fraction=0.8)
        args.attention_backend = "trtllm_mla"

        with (
            patch.object(envs.SGLANG_DISAGG_STAGING_BUFFER, "get", return_value=False),
        ):
            handle_kv_cache_sharding(args, 80 * 1024)

        self.assertEqual(resolution_result(args, "chunked_prefill_size"), 2112)

    def test_mla_without_cp_rejects_attention_dp(self):
        for backend in ("fa3", "trtllm_mla"):
            with self.subTest(backend=backend):
                args = self._rounding_args(
                    raw_mem_fraction=0.8, resolved_mem_fraction=0.8
                )
                args.attention_backend = backend
                args.attn_dp_size = 2

                with (
                    envs.SGLANG_DISAGG_STAGING_BUFFER.override(False),
                    self.assertRaisesRegex(ValueError, "set --attn-dp-size=1"),
                ):
                    handle_kv_cache_sharding(args, 80 * 1024)

    def test_mla_without_cp_allows_data_parallel_replicas(self):
        args = self._rounding_args(raw_mem_fraction=0.8, resolved_mem_fraction=0.8)
        args.dp_size = 2

        with envs.SGLANG_DISAGG_STAGING_BUFFER.override(False):
            handle_kv_cache_sharding(args, 80 * 1024)

        self.assertEqual(resolution_result(args, "chunked_prefill_size"), 2112)

    def test_trtllm_mla_rejects_unsupported_shard_topologies(self):
        cases = (
            (False, 1, False, "requires an MLA model"),
            (True, 2, False, "only supports plain-TP MLA"),
            (True, 1, True, "requires chunked prefix caching"),
        )
        for is_mla, attn_cp_size, disable_chunked_prefix_cache, error in cases:
            with self.subTest(error=error):
                args = self._args()
                args.attention_backend = "trtllm_mla"
                args._model_config.attention_arch = (
                    AttentionArch.MLA if is_mla else AttentionArch.MHA
                )
                view = SimpleNamespace(
                    attn_cp_size=attn_cp_size,
                    disable_chunked_prefix_cache=disable_chunked_prefix_cache,
                )

                with self.assertRaisesRegex(ValueError, error):
                    validate_kv_shard_attention_backend(args, view)

    def test_hisparse_allocator_is_rejected(self):
        args = self._args(enable_hisparse=True)

        with self.assertRaisesRegex(ValueError, "does not support --enable-hisparse"):
            handle_kv_cache_sharding(args)

    def test_hicache_storage_allowlist(self):
        self.assertTrue(kv_shard_storage_backend_supported("file"))
        self.assertTrue(kv_shard_storage_backend_supported("mooncake"))
        with (
            patch(
                "sglang.srt.arg_groups.kv_shard_hook._KV_SHARD_STORAGE_BACKENDS",
                {"file", "mooncake"},
            ),
            envs.SGLANG_DISAGG_STAGING_BUFFER.override(False),
        ):
            register_kv_shard_storage_backend("dynamic")
            for backend, key_scheme in (
                (None, "rank-suffix"),
                ("file", "unified"),
                ("mooncake", "unified"),
                ("dynamic", "rank-suffix"),
            ):
                with self.subTest(backend=backend):
                    args = self._rounding_args(
                        raw_mem_fraction=0.8, resolved_mem_fraction=0.8
                    )
                    args.enable_hierarchical_cache = True
                    args.hicache_storage_backend = backend
                    args.hicache_host_memory_mode = "cache"
                    args.hicache_storage_key_scheme = key_scheme
                    handle_kv_cache_sharding(args, 80 * 1024)

        for backend in ("dynamic", "fast_file"):
            with self.subTest(backend=backend):
                args = self._args(
                    enable_hierarchical_cache=True, hicache_storage_backend=backend
                )
                with self.assertRaisesRegex(ValueError, backend):
                    handle_kv_cache_sharding(args)

    def test_hicache_native_storage_requires_unified_keys_and_cache_mode(self):
        for backend in ("file", "mooncake"):
            for host_mode, key_scheme, error in (
                ("cache", "rank-suffix", "requires .*key-scheme unified"),
                ("buffer_only", "unified", "requires .*host-memory-mode cache"),
            ):
                with self.subTest(
                    backend=backend, host_mode=host_mode, key_scheme=key_scheme
                ):
                    args = self._args(
                        enable_hierarchical_cache=True,
                        hicache_host_memory_mode=host_mode,
                        hicache_storage_backend=backend,
                        hicache_storage_key_scheme=key_scheme,
                    )
                    with self.assertRaisesRegex(ValueError, error):
                        handle_kv_cache_sharding(args)

    def test_hicache_native_storage_rejects_dsa(self):
        for backend in ("file", "mooncake"):
            with self.subTest(backend=backend):
                args = self._args(
                    enable_hierarchical_cache=True,
                    hicache_host_memory_mode="cache",
                    hicache_storage_backend=backend,
                    hicache_storage_key_scheme="unified",
                )
                args._model_config.hf_config = SimpleNamespace(
                    architectures=["GlmMoeDsaForCausalLM"], index_topk=2048
                )
                with self.assertRaisesRegex(ValueError, "for DSA models"):
                    handle_kv_cache_sharding(args)

    def test_incompatible_cache_tree_modes_are_rejected(self):
        cases = (
            ({"radix_cache_backend": "custom"}, "built-in UnifiedRadixCache"),
            (
                {
                    "enable_unified_cache_external_linker": True,
                    "unified_cache_external_linker_backend": "mori",
                },
                "supports only the Mooncake external linker",
            ),
            (
                {"enable_streaming_session": True},
                "does not support streaming sessions",
            ),
            (
                {"enable_session_radix_cache": True},
                "does not support session radix cache yet",
            ),
        )
        for overrides, error in cases:
            with self.subTest(overrides=overrides):
                with self.assertRaisesRegex(ValueError, error):
                    handle_kv_cache_sharding(self._args(**overrides))

    def test_both_tree_cores_are_accepted(self):
        for backend in ("python", "rust"):
            for disable_radix_cache in (False, True):
                with self.subTest(
                    backend=backend, disable_radix_cache=disable_radix_cache
                ):
                    args = self._rounding_args(
                        raw_mem_fraction=0.8, resolved_mem_fraction=0.8
                    )
                    args.disable_radix_cache = disable_radix_cache
                    with (
                        envs.SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND.override(backend),
                        envs.SGLANG_DISAGG_STAGING_BUFFER.override(False),
                    ):
                        handle_kv_cache_sharding(args, 80 * 1024)
                    self.assertEqual(
                        resolution_result(args, "chunked_prefill_size"), 2112
                    )

    def test_dynamic_chunking_is_rejected_only_when_pipeline_parallelism_uses_it(self):
        for pp_size in (1, 2):
            with self.subTest(pp_size=pp_size):
                args = self._rounding_args(
                    raw_mem_fraction=0.8, resolved_mem_fraction=0.8
                )
                args.enable_dynamic_chunking = True
                args.pp_size = pp_size
                with envs.SGLANG_DISAGG_STAGING_BUFFER.override(False):
                    if pp_size > 1:
                        with self.assertRaisesRegex(
                            ValueError, "dynamic chunk sizing with pipeline parallelism"
                        ):
                            handle_kv_cache_sharding(args, 80 * 1024)
                    else:
                        handle_kv_cache_sharding(args, 80 * 1024)
                        self.assertEqual(
                            resolution_result(args, "chunked_prefill_size"), 2112
                        )

    def test_chunk_rounding_expands_automatic_activation_headroom(self):
        args = self._rounding_args(raw_mem_fraction=None, resolved_mem_fraction=0.9)
        gpu_mem = 80 * 1024

        with (
            patch.object(envs.SGLANG_DISAGG_STAGING_BUFFER, "get", return_value=False),
        ):
            handle_kv_cache_sharding(args, gpu_mem)

        rounded = 2112  # ceil(2050 / page_size) * 64; 33 pages across two shards
        expected_fraction = 0.9 - 1.5 * (rounded - 2050) / gpu_mem
        self.assertEqual(resolution_result(args, "chunked_prefill_size"), rounded)
        self.assertAlmostEqual(
            resolution_result(args, "mem_fraction_static"), expected_fraction
        )

    def test_page_aligned_chunk_need_not_span_the_whole_shard_group(self):
        args = self._rounding_args(raw_mem_fraction=None, resolved_mem_fraction=0.9)
        args.chunked_prefill_size = 2112  # 33 pages, not divisible by TP size 2.
        with envs.SGLANG_DISAGG_STAGING_BUFFER.override(False):
            handle_kv_cache_sharding(args, 80 * 1024)

        self.assertEqual(resolution_result(args, "chunked_prefill_size"), 2112)
        self.assertEqual(resolution_result(args, "mem_fraction_static"), 0.9)

    def test_chunk_rounding_preserves_explicit_mem_fraction(self):
        args = self._rounding_args(raw_mem_fraction=0.8, resolved_mem_fraction=0.8)

        with (
            patch.object(envs.SGLANG_DISAGG_STAGING_BUFFER, "get", return_value=False),
        ):
            handle_kv_cache_sharding(args, 80 * 1024)

        self.assertEqual(resolution_result(args, "chunked_prefill_size"), 2112)
        self.assertEqual(resolution_result(args, "mem_fraction_static"), 0.8)

    def test_final_pass_rejects_late_model_capability_overrides(self):
        cases = (
            ({"attention_backend": "triton"}, "requires the fa3"),
            ({"chunked_prefill_size": -1}, "requires chunked prefill"),
        )
        with (
            patch.object(envs.SGLANG_DISAGG_STAGING_BUFFER, "get", return_value=False),
        ):
            for declarations, error in cases:
                with self.subTest(declarations=declarations):
                    args = self._rounding_args(
                        raw_mem_fraction=0.8, resolved_mem_fraction=0.8
                    )
                    handle_kv_cache_sharding(args, 80 * 1024)
                    declare_resolution(args, "late_model_capability", **declarations)

                    with self.assertRaisesRegex(ValueError, error):
                        handle_kv_cache_sharding(args, 80 * 1024)


class TestVlmMemFractionReserve(CustomTestCase):
    """Without post-capture sizing, a VLM's fraction reserves memory for its
    vision tower; one whose config the estimate cannot read gets nothing."""

    GPU_MEM = 275040  # B300, MiB

    def _adjust(self, hf_config, post_capture=False):
        return adjust_mem_fraction_for_vlm(
            0.905,
            SimpleNamespace(hf_config=hf_config),
            post_capture,
            self.GPU_MEM,
        )

    def test_flattened_vision_tower_gets_the_fixed_reserve(self):
        # DeepSeek-V4.1 keeps its vision tower in top-level fields, with no
        # vision_config; it used to keep the text-only fraction.
        dsv41 = SimpleNamespace(vision_n_layers=32, vision_dim=1024)
        self.assertAlmostEqual(self._adjust(dsv41), 0.905 - 8 * 1024 / self.GPU_MEM)
        self.assertAlmostEqual(
            self._adjust(dsv41, post_capture=True), 0.905 - 8 * 1024 / self.GPU_MEM
        )

    def test_unchanged_without_a_vision_tower(self):
        self.assertEqual(self._adjust(SimpleNamespace(vision_n_layers=0)), 0.905)
        self.assertEqual(self._adjust(SimpleNamespace()), 0.905)

    def test_vision_config_keeps_the_size_based_estimate(self):
        vision_config = SimpleNamespace(num_hidden_layers=32, hidden_size=1024)
        self.assertAlmostEqual(
            self._adjust(SimpleNamespace(vision_config=vision_config)),
            0.905 * 0.95 * (1.0 - 0.1 * (32 / 24 - 1.0)),
        )


class TestDcpKvEventContract(CustomTestCase):
    """DCP widens the radix-tree page to page_size * dcp_size, which the
    advertised KV-event block size must reflect."""

    KV_EVENTS = '{"publisher":"zmq","topic":"kv","endpoint":"tcp://*:5557"}'

    def test_kv_events_descriptor_reports_logical_block_size(self):
        """Advertising the physical page_size made every KV-aware router hash
        prompts at a width no emitted block can match, silently pinning its
        hit rate to zero while stores kept applying cleanly."""
        args = ServerArgs(
            model_path="dummy",
            tp_size=4,
            dcp_size=4,
            page_size=64,
            kv_events_config=self.KV_EVENTS,
        )
        self.assertEqual(describe_kv_events_publisher(args)["block_size"], 256)
        args = ServerArgs(
            model_path="dummy", page_size=64, kv_events_config=self.KV_EVENTS
        )
        self.assertEqual(describe_kv_events_publisher(args)["block_size"], 64)

    def test_kv_event_block_size_widens_a_single_token_page(self):
        # page_size=1 + DCP is a real deployment shape: the allocator is still
        # paged, at dcp_size.
        from sglang.srt.arg_groups.model_override_base import resolving_view
        from sglang.srt.arg_groups.overrides import kv_event_block_size_of

        args = ServerArgs(model_path="dummy", tp_size=8, dcp_size=8, page_size=1)
        self.assertEqual(kv_event_block_size_of(resolving_view(args)), 8)


class TestTheInputIsSealedDuringResolution(CustomTestCase):
    """The record holds what the operator asked for, and resolution does not
    write it -- enforced, not merely observed.

    The guard used to arm only once resolution had *finished*, so for the whole
    length of the pipeline nothing stopped a resolver from assigning a field.
    Nothing in-tree did, but a resolver that started to would overwrite the
    input the record exists to remember, and the defect is invisible: the value
    it wrote is indistinguishable from a value the operator typed.
    """

    def test_a_write_before_resolution_is_fine(self):
        """Callers assemble the record however they like."""
        server_args = ServerArgs(model_path="/tmp/x")
        server_args.tp_size = 2
        self.assertEqual(server_args.tp_size, 2)

    def test_a_write_during_resolution_is_refused(self):
        server_args = ServerArgs(model_path="dummy", device="cuda")
        # The seal is what the pipeline runs under; drive it directly rather
        # than injecting a violation into a real handler.
        msgspec.Struct.__setattr__(server_args, "_input_frozen", True)
        with self.assertRaisesRegex(AttributeError, "during resolution"):
            server_args.tp_size = 4
        # and the message says what to do instead
        try:
            server_args.tp_size = 4
        except AttributeError as caught:
            self.assertIn("declare_resolution", str(caught))

    def test_the_seal_comes_off_when_resolution_ends(self):
        """`_resolution_finished` takes over; the two messages are different
        because the fix is different."""
        server_args = ServerArgs(model_path="dummy", device="cuda")
        server_args.resolve_once()
        self.assertFalse(getattr(server_args, "_input_frozen", False))
        with self.assertRaisesRegex(AttributeError, "after resolution"):
            server_args.tp_size = 4

    def test_it_has_no_exception(self):
        """A resolver from outside this tree assigns fields -- an interface this
        tree does not own -- and it still does not reach the record.

        `record_foreign_defaults` hands it a stand-in: the assignment is
        captured and declared, the field keeps the operator's input, and the
        seal stays armed for the whole call. There used to be a named lift for
        this, which made the record the one thing resolution could write.
        """
        from sglang.srt.arg_groups.overrides import (
            record_foreign_defaults,
            resolution_result,
        )

        server_args = ServerArgs(model_path="dummy", device="cuda")
        msgspec.Struct.__setattr__(server_args, "_input_frozen", True)

        def foreign(config):
            # What a plugin does: read what is decided, assign a default.
            assert config.tp_size == 1
            config.tp_size = 4

        record_foreign_defaults(server_args, "platform:probe", foreign)

        self.assertEqual(resolution_result(server_args, "tp_size"), 4)
        self.assertEqual(server_args.tp_size, 1, "the record is the input")
        with self.assertRaisesRegex(AttributeError, "during resolution"):
            server_args.tp_size = 8

    def test_a_failed_resolution_does_not_leave_it_sealed(self):
        """A record that failed resolution is still the operator's input, and
        `resolve_once` already refuses to re-run on it. Leaving the seal armed
        would make the failure look like a different one to anyone inspecting
        the record afterwards."""
        server_args = ServerArgs(
            model_path="dummy", device="cuda", prefill_decode_interval=-5
        )
        with self.assertRaisesRegex(ValueError, "prefill-decode-interval"):
            server_args.resolve_once()
        self.assertFalse(getattr(server_args, "_input_frozen", False))


class TestLaunchCommand(CustomTestCase):
    """The record answers what was asked for, not only what was decided.

    `resolved_dict` and `launch_command` are different questions, and neither
    recovers the other: a field the operator never set resolves to the same
    value as one they set to what resolution would have picked anyway.
    """

    def test_the_launcher_records_what_it_parsed(self):
        server_args = prepare_server_args(
            ["--model-path", "/tmp/x", "--tp-size", "2", "--log-level", "warning"]
        )
        self.assertEqual(
            server_args.launch_command,
            "--model-path /tmp/x --tp-size 2 --log-level warning",
        )

    def test_a_record_nobody_launched_has_no_command(self):
        self.assertIsNone(ServerArgs(model_path="/tmp/x").launch_command)

    def test_it_crosses_a_process_boundary(self):
        """The scheduler and detokenizer get the record by pickle, and they
        answer `/server_info` for their own process."""
        server_args = prepare_server_args(["--model-path", "/tmp/x"])
        self.assertEqual(
            pickle.loads(pickle.dumps(server_args)).launch_command,
            server_args.launch_command,
        )

    def test_it_is_not_a_config_field(self):
        """It describes how the configuration was asked for, so it is not part
        of the configuration: no CLI flag, no namespace, not in the bags."""
        self.assertNotIn(
            "launch_command", {f.name for f in msgspec.structs.fields(ServerArgs)}
        )
        self.assertNotIn(
            "launch_command", ServerArgs(model_path="/tmp/x").resolved_dict()
        )


class TestAccessKeyRedaction(CustomTestCase):
    """The access keys, the TLS key password and the HiCache storage config
    reach nothing that reports the configuration: not the launch command,
    `/server_info`, the startup log or the record's repr. Anyone holding the
    API key can read those, and the admin key must stay out of their reach."""

    # Spellings argparse accepts: an abbreviation with `=`, a value with a
    # space, a value that spells another key flag, and a repeated flag.
    ARGV = [
        "--model-path",
        "/tmp/x",
        "--api-key",
        "alpha beta",
        "--admin-api-ke=alpha-admin",
        "--api-key=--admin-api-key=x",
        "--admin-api-key",
        "second-admin",
        "--ssl-keyfile-password",
        "tls-secret",
        "--hicache-storage-backend-extra-config",
        '{"secret_key": "s3-secret"}',
    ]
    SECRETS = (
        "alpha beta",
        "alpha-admin",
        "--admin-api-key=x",
        "second-admin",
        "tls-secret",
        "s3-secret",
    )

    def _assert_no_secret(self, text: str):
        for secret in self.SECRETS:
            self.assertNotIn(secret, text)

    def test_launch_command_redacts_every_spelling(self):
        server_args = prepare_server_args(self.ARGV)
        self.assertEqual(
            server_args.launch_command,
            "--model-path /tmp/x --api-key <redacted> --admin-api-ke=<redacted> "
            "--api-key=<redacted> --admin-api-key <redacted> "
            "--ssl-keyfile-password <redacted> "
            "--hicache-storage-backend-extra-config <redacted>",
        )
        # Redaction is for display only: the server still authenticates with
        # the values the operator gave, the last of each repeated flag.
        self.assertEqual(server_args.api_key, "--admin-api-key=x")
        self.assertEqual(server_args.admin_api_key, "second-admin")

    def test_server_info_reports_whether_a_key_is_set_not_its_value(self):
        from sglang.srt.entrypoints.server_utils import build_server_info

        info = build_server_info(prepare_server_args(self.ARGV), {})
        self.assertEqual(info["api_key"], "<redacted>")
        self.assertEqual(info["admin_api_key"], "<redacted>")
        self.assertEqual(info["ssl_keyfile_password"], "<redacted>")
        self.assertEqual(info["hicache_storage_backend_extra_config"], "<redacted>")
        self._assert_no_secret(json.dumps(info, default=str))
        unset = build_server_info(prepare_server_args(["--model-path", "/tmp/x"]), {})
        self.assertIsNone(unset["api_key"])
        self.assertIsNone(unset["admin_api_key"])
        self.assertIsNone(unset["ssl_keyfile_password"])

    def test_startup_log_and_repr(self):
        from sglang.srt.entrypoints.engine import _server_args_for_logging

        server_args = prepare_server_args(self.ARGV)
        self._assert_no_secret(str(_server_args_for_logging(server_args)))
        self._assert_no_secret(repr(server_args))


class TestNoneMeansUnset(CustomTestCase):
    """A valued field the resolution rewrites carries `None` for "not set".

    `mamba_full_memory_ratio` used to default to 0.9, so a model family asking
    "did the operator leave this alone?" had to compare against the class
    default -- which stops being true the moment anything declares the field
    first, and says nothing at all if the operator happens to pass 0.9. `None`
    answers both, and the generic value lands during resolution instead.
    """

    def _resolved(self, **kwargs):
        server_args = ServerArgs(model_path=self._checkpoint(), device="cuda", **kwargs)
        server_args.resolve_once()
        return resolution_result(server_args, "mamba_full_memory_ratio")

    def _checkpoint(self) -> str:
        directory = tempfile.mkdtemp(prefix="none_means_unset_")
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
        with open(os.path.join(directory, "config.json"), "w") as handle:
            json.dump(
                {
                    "architectures": ["LlamaForCausalLM"],
                    "model_type": "llama",
                    "hidden_size": 16,
                    "intermediate_size": 32,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 2,
                    "num_hidden_layers": 2,
                    "vocab_size": 128,
                    "max_position_embeddings": 2048,
                },
                handle,
            )
        return directory

    def test_the_record_keeps_none_and_resolution_supplies_the_value(self):
        server_args = ServerArgs(model_path=self._checkpoint(), device="cuda")
        self.assertIsNone(server_args.mamba_full_memory_ratio)
        server_args.resolve_once()
        # The record still carries what the operator typed; the value is the
        # resolution's.
        self.assertIsNone(server_args.mamba_full_memory_ratio)
        self.assertEqual(resolution_result(server_args, "mamba_full_memory_ratio"), 0.9)

    def test_an_explicit_value_is_never_overwritten(self):
        self.assertEqual(self._resolved(mamba_full_memory_ratio=0.5), 0.5)

    def test_the_swa_ratio_behaves_the_same_way(self):
        server_args = ServerArgs(model_path=self._checkpoint(), device="cuda")
        self.assertIsNone(server_args.swa_full_tokens_ratio)
        server_args.resolve_once()
        self.assertEqual(resolution_result(server_args, "swa_full_tokens_ratio"), 0.8)

        explicit = ServerArgs(
            model_path=self._checkpoint(), device="cuda", swa_full_tokens_ratio=0.3
        )
        explicit.resolve_once()
        self.assertEqual(resolution_result(explicit, "swa_full_tokens_ratio"), 0.3)

    def test_the_swa_ratio_is_still_range_checked(self):
        """The check reads the resolved value, so `None` must be gone by then."""
        with self.assertRaisesRegex(ValueError, "swa-full-tokens-ratio"):
            ServerArgs(
                model_path=self._checkpoint(),
                device="cuda",
                swa_full_tokens_ratio=0.0,
            ).resolve_once()

    def test_a_dummy_model_still_gets_the_generic_values(self):
        """The dummy short circuit returns long before the normal fill slot.

        The families it skips are exactly the ones that would have claimed
        these fields, so the generic values have to land on the way out --
        otherwise every bag on this path holds None where it used to hold a
        ratio.
        """
        server_args = ServerArgs(model_path="dummy", device="cuda")
        server_args.resolve_once()
        self.assertEqual(resolution_result(server_args, "swa_full_tokens_ratio"), 0.8)
        self.assertEqual(resolution_result(server_args, "mamba_full_memory_ratio"), 0.9)

    def test_an_explicit_value_equal_to_the_generic_one_still_reads_as_set(self):
        """The case the class-default comparison could never see."""
        server_args = ServerArgs(
            model_path=self._checkpoint(), device="cuda", mamba_full_memory_ratio=0.9
        )
        self.assertIsNotNone(server_args.mamba_full_memory_ratio)


class TestDcpGroupGeometryValidation(CustomTestCase):
    """A DCP group must be a whole number of ranks inside one attention-TP
    group -- one DP replica at one CP rank.

    Both group families are built as contiguous chunks of the same TP group:
    DCP in chunks of dcp_size, attention-TP in chunks of attn_tp_size. So the
    binding constraint is attn_tp_size % dcp_size, and tp_size % dcp_size does
    not imply it.
    """

    @staticmethod
    def _args(**kwargs):
        args = ServerArgs(model_path="dummy", **kwargs)
        args._model_config = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["LlamaForCausalLM"]),
            hf_text_config=SimpleNamespace(model_type="llama"),
            is_multimodal=False,
        )
        return args

    def test_ragged_split_is_rejected(self):
        with self.assertRaises(ValueError) as caught:
            handle_context_parallelism(self._args(tp_size=4, dcp_size=3))
        self.assertIn("--dcp-size", str(caught.exception))
        self.assertIn("tp_size=4", str(caught.exception))

    def test_dcp_wider_than_the_attention_tp_group_is_rejected(self):
        """The case tp_size % dcp_size misses: 4 % 4 == 0, but DP attention
        halves the attention-TP width, so a 4-rank DCP group would straddle two
        replicas decoding different batches."""
        with self.assertRaises(ValueError) as caught:
            handle_context_parallelism(
                self._args(tp_size=4, attn_dp_size=2, dcp_size=4)
            )
        self.assertIn("attn_tp_size=2", str(caught.exception))

    def test_cp_declared_by_a_model_override_is_counted(self):
        """Prefill-CP model overrides declare attn_cp_size during resolution,
        after the DCP flags are read; the check must see the declared width."""
        args = self._args(tp_size=4, dcp_size=4)
        declare_resolution(args, "test", attn_cp_size=2)
        with self.assertRaises(ValueError) as caught:
            handle_context_parallelism(args)
        self.assertIn("attn_cp_size=2", str(caught.exception))

    def test_dcp_nested_inside_each_dp_replica_is_accepted(self):
        # Two 2-rank DCP groups, one per replica: [0,1] and [2,3].
        handle_context_parallelism(self._args(tp_size=4, attn_dp_size=2, dcp_size=2))


class TestRustServerDpAttentionControlBroadcast(unittest.TestCase):
    """Under the Rust server every attention-DP leader hosts its own listener;
    a control request (abort, server info) sent to a leader other than rank 0
    must reach its scheduler instead of being overwritten by rank 0's
    broadcast."""

    def test_rust_server_broadcasts_control_within_each_dp_group(self):
        server_args = ServerArgs(
            model_path="dummy",
            attn_dp_size=2,
            tp_size=2,
            chunked_prefill_size=8192,
            cuda_graph_config=CudaGraphConfig(
                prefill=PhaseConfig(backend=Backend.DISABLED)
            ),
        )
        with envs.SGLANG_RUST_SERVER.override(True):
            parallel_hook.handle_data_parallelism(server_args)
        self.assertTrue(
            resolution_result(
                server_args, "enable_dp_attention_local_control_broadcast", False
            )
        )


class TestRustServerPrefillReplicaDp(CustomTestCase):
    def test_prefill_rejects_replica_dp(self):
        """A plain-DP prefill replica's listener must not advertise a KV
        bootstrap registry its ranks never register with."""

        def args(**kwargs):
            return ServerArgs(
                model_path="dummy",
                served_model_name="dummy",
                chunked_prefill_size=-1,
                **kwargs,
            )

        with (
            envs.SGLANG_RUST_SERVER.override(True),
            self.assertRaisesRegex(ValueError, "prefill does not support"),
        ):
            args(disaggregation_mode="prefill", dp_size=2).check_server_args()

        for rust_server, kwargs in (
            (True, dict(disaggregation_mode="prefill", tp_size=2, attn_dp_size=2)),
            (True, dict(disaggregation_mode="decode", dp_size=2)),
            (False, dict(disaggregation_mode="prefill", dp_size=2)),
        ):
            with (
                self.subTest(rust_server=rust_server, **kwargs),
                envs.SGLANG_RUST_SERVER.override(rust_server),
            ):
                args(**kwargs).check_server_args()


class TestUniBoostPriorityArgs(CustomTestCase):
    def test_priority_scheduling_requires_fixed_gamma(self):
        for priority, adaptive in ((True, False), (False, True), (True, True)):
            with self.subTest(priority=priority, adaptive=adaptive):
                args = ServerArgs(
                    model_path="dummy",
                    served_model_name="dummy",
                    page_size=1,
                    chunked_prefill_size=4096,
                    schedule_policy="uniboost",
                    enable_priority_scheduling=priority,
                    enable_uniboost_gamma_ada=adaptive,
                )
                if priority and adaptive:
                    with self.assertRaisesRegex(
                        ValueError,
                        "gamma-ada is incompatible with --enable-priority-scheduling",
                    ):
                        args.check_server_args()
                else:
                    args.check_server_args()


class TestTpLmHeadAllToAllNcclGraphRegister(unittest.TestCase):
    """A decode graph that can capture a collective must not run with NCCL's
    graph buffer registration: the registered graph-pool temporaries alias
    tensors the pool hands out later, and replay then deadlocks."""

    def _resolve(self, **kwargs):
        # The handler reads the DP-adjusted prefill knobs the pipeline would
        # have settled by then; the dummy-model pipeline itself returns early.
        fields = dict(
            model_path="dummy",
            attn_dp_size=2,
            tp_size=2,
            chunked_prefill_size=8192,
            cuda_graph_config=CudaGraphConfig(
                prefill=PhaseConfig(backend=Backend.DISABLED)
            ),
        )
        fields.update(kwargs)
        server_args = ServerArgs(**fields)
        parallel_hook.handle_data_parallelism(server_args)
        return server_args

    def test_pure_dp_decode_node_disables_nccl_graph_register(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NCCL_GRAPH_REGISTER", None)
            server_args = self._resolve(disaggregation_mode="decode")
            self.assertTrue(
                resolution_result(server_args, "enable_tp_lm_head_all_to_all")
            )
            self.assertEqual(os.environ.get("NCCL_GRAPH_REGISTER"), "0")

    def test_explicit_nccl_graph_register_is_kept(self):
        with patch.dict(os.environ, {"NCCL_GRAPH_REGISTER": "1"}, clear=False):
            with self.assertLogs(parallel_hook.logger, level="WARNING") as logs:
                self._resolve(disaggregation_mode="decode")
            self.assertEqual(os.environ["NCCL_GRAPH_REGISTER"], "1")
            self.assertIn("NCCL_GRAPH_REGISTER=1", "\n".join(logs.output))

    def test_without_all_to_all_registration_still_defaults_off(self):
        # The hazard is the graph-captured collective, not the feature that
        # happens to issue it, so the default holds with the all-to-all off.
        for kwargs in (
            {},
            {"disaggregation_mode": "decode", "enable_dp_lm_head": True},
        ):
            with self.subTest(**kwargs), patch.dict(os.environ, {}, clear=False):
                os.environ.pop("NCCL_GRAPH_REGISTER", None)
                server_args = self._resolve(**kwargs)
                self.assertFalse(
                    resolution_result(server_args, "enable_tp_lm_head_all_to_all")
                )
                self.assertEqual(os.environ.get("NCCL_GRAPH_REGISTER"), "0")

    def test_plain_tp_defaults_off(self):
        # The motivating shape: plain TP with the all-to-all and memory saver off.
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NCCL_GRAPH_REGISTER", None)
            server_args = self._resolve(
                attn_dp_size=1,
                tp_size=2,
                enable_tp_lm_head_all_to_all=False,
                enable_memory_saver=False,
            )
            self.assertFalse(
                resolution_result(server_args, "enable_tp_lm_head_all_to_all")
            )
            self.assertEqual(os.environ.get("NCCL_GRAPH_REGISTER"), "0")

    def test_pausable_graph_pool_defaults_off(self):
        # Isolates the torch_memory_saver trigger: the all-to-all stays off, so
        # only the remapped graph pool can account for the default.
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NCCL_GRAPH_REGISTER", None)
            server_args = self._resolve(enable_memory_saver=True)
            self.assertFalse(
                resolution_result(server_args, "enable_tp_lm_head_all_to_all")
            )
            self.assertEqual(os.environ.get("NCCL_GRAPH_REGISTER"), "0")

    def test_prefill_only_capture_defaults_off(self):
        # Decode capture off, prefill still capturing into the same pausable
        # pool: the collective is in a graph either way, so the registration has
        # to go regardless of which phase holds it.
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NCCL_GRAPH_REGISTER", None)
            self._resolve(
                enable_memory_saver=True,
                cuda_graph_config=CudaGraphConfig(
                    decode=PhaseConfig(backend=Backend.DISABLED),
                    prefill=PhaseConfig(backend=Backend.FULL),
                ),
            )
            self.assertEqual(os.environ.get("NCCL_GRAPH_REGISTER"), "0")

    def test_single_rank_env_is_untouched(self):
        # One rank issues no collective, so a capture registers nothing.
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NCCL_GRAPH_REGISTER", None)
            self._resolve(attn_dp_size=1, tp_size=1)
            self.assertNotIn("NCCL_GRAPH_REGISTER", os.environ)

    def test_disabled_decode_graph_env_is_untouched(self):
        # Without a decode graph no registration outlives the collective.
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NCCL_GRAPH_REGISTER", None)
            self._resolve(
                cuda_graph_config=CudaGraphConfig(
                    decode=PhaseConfig(backend=Backend.DISABLED),
                    prefill=PhaseConfig(backend=Backend.DISABLED),
                )
            )
            self.assertNotIn("NCCL_GRAPH_REGISTER", os.environ)


class TestDcpCommBackendDefault(CustomTestCase):
    def _resolved(self, **fields):
        args = ServerArgs(model_path="dummy", tp_size=8, **fields)
        parallel_hook.handle_decode_context_parallelism(args)
        return resolution_result(args, "dcp_comm_backend")

    def test_no_dcp_is_ag_rs(self):
        self.assertEqual(self._resolved(dcp_size=1), "ag_rs")

    @override_platform(is_npu=True, is_cuda=False, is_hip=False, is_xpu=False)
    def test_npu_supports_dcp(self):
        with patch(
            "sglang.srt.arg_groups.overrides.is_fi_a2a_supported", return_value=False
        ):
            self.assertEqual(self._resolved(dcp_size=2), "a2a")

    @override_platform(is_cuda=True, is_hip=False)
    def test_fi_a2a_where_supported(self):
        with patch(
            "sglang.srt.arg_groups.overrides.is_fi_a2a_supported", return_value=True
        ):
            self.assertEqual(self._resolved(dcp_size=4), "fi_a2a")

    @override_platform(is_cuda=True, is_hip=False)
    def test_a2a_on_cuda_without_mnnvl(self):
        with patch(
            "sglang.srt.arg_groups.overrides.is_fi_a2a_supported", return_value=False
        ):
            self.assertEqual(self._resolved(dcp_size=4), "a2a")

    @override_platform(is_cuda=False, is_hip=False, is_xpu=False, is_npu=False)
    def test_ag_rs_off_cuda(self):
        with patch(
            "sglang.srt.arg_groups.overrides.is_fi_a2a_supported", return_value=False
        ):
            self.assertEqual(self._resolved(dcp_size=4), "ag_rs")

    @override_platform(is_xpu=True, is_cuda=False, is_hip=False)
    def test_a2a_on_xpu(self):
        with patch(
            "sglang.srt.arg_groups.overrides.is_fi_a2a_supported", return_value=False
        ):
            self.assertEqual(self._resolved(dcp_size=2), "a2a")

    @override_platform(is_cuda=True, is_hip=False)
    def test_explicit_value_wins(self):
        with patch(
            "sglang.srt.arg_groups.overrides.is_fi_a2a_supported", return_value=True
        ):
            self.assertEqual(
                self._resolved(dcp_size=4, dcp_comm_backend="ag_rs"), "ag_rs"
            )


class TestParserChoices(CustomTestCase):
    """The choices come from dependency-free name lists, but `cli/serve.py`
    loads plugins before parsing, so a plugin's parser must still be accepted."""

    def test_a_plugin_registered_parser_is_accepted(self):
        from sglang.srt.function_call.function_call_parser import FunctionCallParser
        from sglang.srt.parser.reasoning_parser import ReasoningParser

        ReasoningParser.DetectorMap["plugin-reasoning"] = object
        FunctionCallParser.ToolCallParserEnum["plugin-toolcall"] = object
        try:
            parser = argparse.ArgumentParser()
            ServerArgs.add_cli_args(parser)
            args = parser.parse_args(
                [
                    "--model-path",
                    "dummy-model",
                    "--reasoning-parser",
                    "plugin-reasoning",
                    "--tool-call-parser",
                    "plugin-toolcall",
                ]
            )
        finally:
            del ReasoningParser.DetectorMap["plugin-reasoning"]
            del FunctionCallParser.ToolCallParserEnum["plugin-toolcall"]
        self.assertEqual(args.reasoning_parser, "plugin-reasoning")
        self.assertEqual(args.tool_call_parser, "plugin-toolcall")

    def test_name_lists_are_used_when_the_registries_are_not_imported(self):
        from sglang.srt.function_call.parser_names import TOOL_CALL_PARSER_NAMES
        from sglang.srt.parser.reasoning_parser_names import REASONING_PARSER_NAMES

        with patch.dict(server_args_module.sys.modules):
            server_args_module.sys.modules.pop(
                "sglang.srt.parser.reasoning_parser", None
            )
            server_args_module.sys.modules.pop(
                "sglang.srt.function_call.function_call_parser", None
            )
            self.assertEqual(
                server_args_module._reasoning_parser_choices(),
                list(REASONING_PARSER_NAMES),
            )
            self.assertEqual(
                server_args_module._tool_call_parser_choices(),
                list(TOOL_CALL_PARSER_NAMES),
            )


class TestLazyReexports(CustomTestCase):
    def test_the_names_that_lost_their_eager_import_are_still_attributes(self):
        # Out-of-tree code reaches these through `sglang.srt.server_args`; they
        # now resolve through the module __getattr__ instead of a top import.
        from sglang.kernels.ops.kv_canary.consts import RealKvHashMode
        from sglang.srt.function_call.function_call_parser import FunctionCallParser
        from sglang.srt.parser.reasoning_parser import ReasoningParser

        self.assertIs(server_args_module.FunctionCallParser, FunctionCallParser)
        self.assertIs(server_args_module.ReasoningParser, ReasoningParser)
        self.assertIs(server_args_module.RealKvHashMode, RealKvHashMode)

    def test_an_unknown_attribute_still_raises(self):
        with self.assertRaises(AttributeError):
            server_args_module.NotAThing


class TestRustServerUnsupportedArgs(CustomTestCase):
    # A non-default CLI setting for every refused argument.
    REFUSED = {
        "ssl_keyfile": ["--ssl-keyfile", "key.pem"],
        "ssl_certfile": ["--ssl-certfile", "cert.pem"],
        "ssl_ca_certs": ["--ssl-ca-certs", "ca.pem"],
        "ssl_keyfile_password": ["--ssl-keyfile-password", "pw"],
        "enable_ssl_refresh": ["--enable-ssl-refresh"],
        "allowed_local_media_paths": ["--allowed-local-media-paths", "/media"],
        "enable_trace": ["--enable-trace"],
        "completion_template": ["--completion-template", "deepseek_coder"],
        "hf_chat_template_name": ["--hf-chat-template-name", "tool_use"],
        "enable_custom_logit_processor": ["--enable-custom-logit-processor"],
        "enable_return_routed_experts": ["--enable-return-routed-experts"],
        "enable_return_indexer_topk": ["--enable-return-indexer-topk"],
        "enable_mis": ["--enable-mis"],
        "enable_lora": ["--enable-lora"],
        "lora_paths": ["--lora-paths", "adapter=/adapters/a"],
        "tokenizer_mode": ["--tokenizer-mode", "slow"],
        "tokenizer_metrics_allowed_custom_labels": [
            "--tokenizer-metrics-allowed-custom-labels",
            "tenant",
        ],
        "mm_preprocess_cache_size_mb": ["--mm-preprocess-cache-size-mb", "512"],
        "language_only": ["--language-only"],
        "checkpoint_engine_wait_weights_before_ready": [
            "--checkpoint-engine-wait-weights-before-ready"
        ],
        "delete_ckpt_after_loading": ["--delete-ckpt-after-loading"],
        "checkpoint_prepare_on_startup": ["--checkpoint-prepare-on-startup"],
        "return_input_ids": ["--return-input-ids"],
        "return_output_ids": ["--return-output-ids"],
        "speculative_token_map_record": ["--speculative-token-map-record"],
    }

    @staticmethod
    def _resolve(cli_args, rust_server=True):
        args = prepare_server_args(["--model-path", "dummy", *cli_args])
        # `override` leaves the variable set when its body raises.
        with patch.dict(os.environ), envs.SGLANG_RUST_SERVER.override(rust_server):
            args.resolve_once()
        return args

    def test_media_policy_reaches_rust_server_config(self):
        from sglang.srt.multimodal.media_io import (
            configure_media_url_security,
            media_url_security_config,
        )
        from sglang.srt.runtime_context import create_context

        self.addCleanup(configure_media_url_security, *media_url_security_config())
        args = self._resolve(
            [
                "--allowed-media-domains",
                "Media.Example.com.",
                "--allow-private-media-hosts",
                "--media-url-max-file-size-mb",
                "8",
            ]
        )
        mm = create_context(args, role="test").config_bag("mm")
        self.assertEqual(list(mm.allowed_media_domains), ["media.example.com"])
        self.assertTrue(mm.allow_private_media_hosts)
        self.assertEqual(mm.media_url_max_file_size_mb, 8)

    def test_every_unsupported_arg_is_refused_by_name(self):
        self.assertEqual(
            set(self.REFUSED), set(validation_hook.RUST_SERVER_UNSUPPORTED_ARGS)
        )
        for name, cli_args in self.REFUSED.items():
            with self.subTest(name=name):
                with self.assertRaisesRegex(
                    ValueError, f"does not support {cli_args[0]}:"
                ):
                    self._resolve(cli_args)
                # The Python frontend honors them.
                self._resolve(cli_args, rust_server=False)

    def test_fastokens_tokenizer_backend_is_accepted(self):
        self._resolve(["--tokenizer-backend", "fastokens"])

    def test_error_names_every_offending_flag(self):
        with self.assertRaises(ValueError) as ctx:
            self._resolve([arg for args in self.REFUSED.values() for arg in args])
        message = str(ctx.exception)
        for cli_args in self.REFUSED.values():
            self.assertIn(cli_args[0], message)

    def test_tool_strict_level_is_refused(self):
        with envs.SGLANG_TOOL_STRICT_LEVEL.override(2):
            with self.assertRaisesRegex(
                ValueError, "does not support SGLANG_TOOL_STRICT_LEVEL:"
            ):
                self._resolve([])
            self._resolve([], rust_server=False)

    def test_external_encoder_handoff_allows_language_only_on_the_rust_server(self):
        with envs.SGLANG_ENABLE_EXTERNAL_ENCODER_HANDOFF.override(True):
            self._resolve(["--language-only"])
            self._resolve(
                ["--language-only", "--encoder-transfer-backend", "zmq_to_scheduler"]
            )
            for flags, rust, error in (
                ([], True, "requires --language-only"),
                (["--language-only"], False, "requires --language-only"),
                (["--language-only", "--pp-size", "2"], True, "PP=1"),
                (["--language-only", "--dp-size", "2"], True, "one DP rank"),
                (
                    [
                        "--language-only",
                        "--encoder-transfer-backend",
                        "zmq_to_tokenizer",
                    ],
                    True,
                    "zmq_to_scheduler",
                ),
                (
                    ["--language-only", "--enable-adaptive-dispatch-to-encoder"],
                    True,
                    "incompatible",
                ),
            ):
                with (
                    self.subTest(flags=flags, rust=rust),
                    self.assertRaisesRegex(ValueError, error),
                ):
                    self._resolve(flags, rust_server=rust)

    def test_args_a_model_package_honors_are_not_refused(self):
        args = prepare_server_args(
            [
                "--model-path",
                "dummy",
                "--mm-preprocess-cache-size-mb",
                "512",
                "--return-output-ids",
            ]
        )
        self.assertEqual(
            validation_hook.rust_server_unsupported_args(
                args, honored={"mm_preprocess_cache_size_mb"}
            ),
            ["--return-output-ids"],
        )

    def test_empty_local_media_allowlist_is_refused_in_rust_server_mode(self):
        with self.assertRaisesRegex(
            ValueError, "does not support --allowed-local-media-paths:"
        ):
            self._resolve(["--allowed-local-media-paths"])
        self._resolve(["--allowed-local-media-paths"], rust_server=False)

    def test_supported_and_default_valued_args_pass(self):
        self._resolve(
            [
                # Accepted in Rust-server mode.
                "--log-requests",
                "--log-requests-level",
                "1",
                "--crash-dump-folder",
                "/tmp/dumps",
                "--trust-remote-code",
                "--enable-request-time-stats-logging",
                "--skip-server-warmup",
                # Honored by the Rust server.
                "--enable-cache-report",
                "--default-chat-template-kwargs",
                '{"enable_thinking": false}',
                "--enable-strict-thinking",
                "--enable-http2",
                "--http2-max-concurrent-streams",
                "64",
                "--api-key",
                "sk-test",
                "--admin-api-key",
                "sk-admin",
                # Run by the Rust server's startup work.
                "--warmups",
                "voice_chat",
                "--gc-warning-threshold-secs",
                "1",
                # Refused arguments at their default values.
                "--tokenizer-mode",
                "auto",
                "--tokenizer-backend",
                "huggingface",
                # The preprocessing cache off, as in the Rust pipelines.
                "--mm-preprocess-cache-size-mb",
                "0",
            ]
        )


class TestPrefillWeightVersionCompatibility(CustomTestCase):
    def test_untracked_kv_paths_rejected(self) -> None:
        """Reject paths that load or produce KV without preserving provenance:
        KV restored from a host or storage tier carries no weight version, and
        PD prefill workers do not stamp prompt tokens yet."""
        # Rust-server mode refuses the flag before the dLLM and speculative
        # checks, with a message this regex also accepts, so pin the mode
        # against an inherited SGLANG_RUST_SERVER=1.
        self.enterContext(envs.SGLANG_RUST_SERVER.override(False))
        flag = "enable-prefill-weight-versions"
        for overrides, message in [
            ({"enable_unified_memory": True}, flag),
            ({"enable_encoder_swa_bounded_replay": True}, flag),
            ({"enable_lmcache": True}, flag),
            ({"enable_unified_cache_external_linker": True}, flag),
            ({"dllm_algorithm": "LowConfidence"}, flag),
            ({"speculative_algorithm": "NGRAM"}, flag),
            ({"speculative_algorithm": "UNO"}, flag),
            ({"speculative_algorithm": "DSPARK"}, flag),
            ({"enable_hierarchical_cache": True}, "enable-hierarchical-cache"),
            ({"disaggregation_mode": "prefill"}, "disaggregation"),
        ]:
            with self.subTest(overrides=overrides):
                args = ServerArgs(
                    model_path="dummy", enable_prefill_weight_versions=True, **overrides
                )
                with self.assertRaisesRegex(ValueError, message):
                    handle_cache_compatibility(args)

    def test_a_plain_engine_is_accepted(self) -> None:
        # Rust-server mode refuses the flag, so pin the mode against an inherited
        # SGLANG_RUST_SERVER=1.
        self.enterContext(envs.SGLANG_RUST_SERVER.override(False))
        handle_cache_compatibility(
            ServerArgs(model_path="dummy", enable_prefill_weight_versions=True)
        )

    def test_rust_response_without_provenance_rejected(self) -> None:
        """Reject the Rust response path that cannot serialize prompt versions."""
        args = ServerArgs(model_path="dummy", enable_prefill_weight_versions=True)
        with envs.SGLANG_RUST_SERVER.override(True):
            with self.assertRaisesRegex(ValueError, "SGLANG_RUST_SERVER"):
                handle_cache_compatibility(args)


class TestPagedExpertsNumResident(unittest.TestCase):
    def test_takes_auto_or_a_positive_count(self):
        from sglang.srt.arg_groups.fields.exec_ import _paged_experts_num_resident

        self.assertIsNone(_paged_experts_num_resident("auto"))
        self.assertEqual(_paged_experts_num_resident("12"), 12)
        for bad in ("0", "-1", "abc", "max", "AUTO", " 12"):
            with self.assertRaises(argparse.ArgumentTypeError):
                _paged_experts_num_resident(bad)


if __name__ == "__main__":
    unittest.main()
