import json
import os
import tempfile
import unittest
from contextlib import nullcontext
from itertools import product
from types import SimpleNamespace
from unittest.mock import Mock, patch

import safetensors.torch
import torch

import sglang.srt.model_loader.loader as loader_mod
from sglang.srt.configs.load_config import LoadConfig, LoadFormat
from sglang.srt.model_loader.loader import DefaultModelLoader, ModelOptModelLoader
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestDefaultCheckpointSelection(CustomTestCase):
    def setUp(self):
        server_args = patch.object(loader_mod, "get_server_args", return_value=None)
        server_args.start()
        self.addCleanup(server_args.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = tmp.name
        self.files = []
        for role, value in (("main", 1.0), ("draft", 2.0)):
            path = os.path.join(self.folder, f"{role}.safetensors")
            safetensors.torch.save_file({role + ".weight": torch.tensor([value])}, path)
            self.files.append(path)
        self.config = SimpleNamespace(
            model_path=self.folder, revision=None, hf_config=SimpleNamespace()
        )
        self.model = SimpleNamespace(
            is_unused_checkpoint_weight=lambda name: not name.startswith("draft.")
        )
        self.loader = DefaultModelLoader(
            LoadConfig(
                load_format="safetensors",
                model_loader_extra_config={"enable_multithread_load": False},
            )
        )

    def test_ordinary_load_does_not_read_unused_shards(self):
        with patch.object(
            loader_mod,
            "get_model",
            return_value=SimpleNamespace(
                weight_loader_disable_mmap=False,
                weight_loader_prefetch_checkpoints=False,
                weight_loader_prefetch_num_threads=1,
                weight_loader_drop_cache_after_load=False,
            ),
        ):
            loaded = dict(self.loader._get_all_weights(self.config, self.model))
        self.assertEqual(set(loaded), {"draft.weight"})
        torch.testing.assert_close(loaded["draft.weight"], torch.tensor([2.0]))

    def test_resolution_filters_before_startup_prefetch(self):
        resolved = self.loader.resolve_model_weights(self.config, self.model)
        self.assertEqual(resolved[0].weight_files, (self.files[1],))
        with patch.object(loader_mod, "_prefetch_all_checkpoints") as prefetch:
            self.loader.start_checkpoint_prefetch(resolved, num_threads=1)
        prefetch.assert_called_once_with([self.files[1]], num_threads=1)

    def test_model_index_options_preserve_draft_shard_selection(self):
        for filename, weight, shard in (
            ("model.safetensors.index.json", "main.weight", self.files[0]),
            ("draft.safetensors.index.json", "draft.weight", self.files[1]),
        ):
            with open(os.path.join(self.folder, filename), "w") as f:
                json.dump({"weight_map": {weight: os.path.basename(shard)}}, f)

        for index_file in (None, "draft.safetensors.index.json"):
            with self.subTest(index_file=index_file):
                self.model.safetensors_index_file = index_file
                resolved = self.loader.resolve_model_weights(self.config, self.model)
                self.assertEqual(resolved[0].weight_files, (self.files[1],))
                with patch.object(
                    loader_mod,
                    "get_model",
                    return_value=SimpleNamespace(
                        weight_loader_disable_mmap=False,
                        weight_loader_prefetch_checkpoints=False,
                        weight_loader_prefetch_num_threads=1,
                        weight_loader_drop_cache_after_load=False,
                    ),
                ):
                    loaded = dict(self.loader._get_all_weights(self.config, self.model))
                self.assertEqual(set(loaded), {"draft.weight"})
                torch.testing.assert_close(loaded["draft.weight"], torch.tensor([2.0]))

    def test_unadapted_model_keeps_all_files(self):
        resolved = self.loader.resolve_model_weights(self.config, SimpleNamespace())
        self.assertEqual(set(resolved[0].weight_files), set(self.files))

    def test_unadapted_deepseek_keeps_original_shards(self):
        from sglang.srt.models.deepseek_v2 import DeepseekV2ForCausalLM

        model = DeepseekV2ForCausalLM.__new__(DeepseekV2ForCausalLM)
        torch.nn.Module.__init__(model)
        model.config = SimpleNamespace(num_hidden_layers=1, num_nextn_predict_layers=1)
        for path, layer, value in zip(self.files, (0, 1), (1.0, 2.0)):
            safetensors.torch.save_file(
                {f"model.layers.{layer}.weight": torch.tensor([value])}, path
            )
        resolved = self.loader.resolve_model_weights(self.config, model)
        self.assertEqual(set(resolved[0].weight_files), set(self.files))

    def test_prefixed_secondary_source_is_not_filtered_in_wrong_name_domain(self):
        source = DefaultModelLoader.Source.init_new(self.config, self.model)
        source.prefix = "nested."
        model = SimpleNamespace(secondary_weights=[source])
        resolved = self.loader.resolve_model_weights(self.config, model)
        self.assertEqual(set(resolved[1].weight_files), set(self.files))

    def test_layer_remapping_preserves_original_file_list(self):
        self.loader.load_config.draft_model_idx = 1
        resolved = self.loader.resolve_model_weights(self.config, self.model)
        self.assertEqual(set(resolved[0].weight_files), set(self.files))

    def test_qwen_main_and_draft_select_their_own_shards(self):
        from sglang.srt.models.qwen3_5 import Qwen3_5ForConditionalGeneration
        from sglang.srt.models.qwen3_5_mtp import Qwen3_5ForCausalLMMTP
        from sglang.srt.models.qwen3_moe import Qwen3MoeForCausalLM
        from sglang.srt.models.qwen3_moe_mtp import Qwen3MoeForCausalLMMTP
        from sglang.srt.models.qwen3_next import Qwen3NextForCausalLM
        from sglang.srt.models.qwen3_next_mtp import Qwen3NextForCausalLMMTP
        from sglang.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration
        from sglang.srt.models.qwen4_exp_mtp import Qwen4ExpForCausalLMMTP

        for path, name, value in zip(
            self.files,
            ("model.layers.0.weight", "mtp.layers.0.weight"),
            (1.0, 2.0),
        ):
            safetensors.torch.save_file({name: torch.tensor([value])}, path)
        for main_cls, draft_cls in (
            (Qwen3MoeForCausalLM, Qwen3MoeForCausalLMMTP),
            (Qwen3NextForCausalLM, Qwen3NextForCausalLMMTP),
            (Qwen3_5ForConditionalGeneration, Qwen3_5ForCausalLMMTP),
            (Qwen4ExpForConditionalGeneration, Qwen4ExpForCausalLMMTP),
        ):
            for model_cls, expected in (
                (main_cls, (self.files[0],)),
                (draft_cls, (self.files[1],)),
            ):
                with self.subTest(model=model_cls.__name__):
                    model = model_cls.__new__(model_cls)
                    torch.nn.Module.__init__(model)
                    resolved = self.loader.resolve_model_weights(self.config, model)
                    self.assertEqual(resolved[0].weight_files, expected)

    def test_pt_checkpoint_does_not_apply_safetensors_selection(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "pytorch_model.pt")
            torch.save({"target.weight": torch.ones(1)}, path)
            model = SimpleNamespace(
                is_unused_checkpoint_weight=lambda _: True,
            )
            loader = DefaultModelLoader(LoadConfig(load_format="pt"))
            config = SimpleNamespace(
                model_path=folder, revision=None, hf_config=SimpleNamespace()
            )
            resolved = loader.resolve_model_weights(config, model)
            self.assertFalse(resolved[0].use_safetensors)
            self.assertEqual(resolved[0].weight_files, (path,))


class TestDefaultModelLoader(CustomTestCase):
    def test_mistral_honors_index_opt_out(self):
        """safetensors_index_file=None must skip the consolidated index too."""
        with tempfile.TemporaryDirectory() as model_path:
            files = [
                os.path.join(model_path, f"consolidated-0000{i}.safetensors")
                for i in (1, 2)
            ]
            for path in files:
                open(path, "w").close()
            with open(
                os.path.join(model_path, "consolidated.safetensors.index.json"), "w"
            ) as f:
                json.dump({"weight_map": {"w": os.path.basename(files[0])}}, f)
            loader = DefaultModelLoader(LoadConfig(load_format=LoadFormat.MISTRAL))
            with patch.object(loader_mod, "get_server_args", return_value=None):
                for index_file, expected in (
                    ("model.safetensors.index.json", files[:1]),
                    (None, files),
                ):
                    with self.subTest(index_file=index_file):
                        _, weight_files, _ = loader._prepare_weights(
                            model_path,
                            None,
                            fall_back_to_pt=False,
                            safetensors_index_file=index_file,
                        )
                        self.assertEqual(sorted(weight_files), expected)

    def test_boot_paths_preserve_load_order_and_custom_override(self):
        class CustomModelLoader(DefaultModelLoader):
            def load_weights_and_postprocess(self, model, weights, target_device):
                events.append("override")
                DefaultModelLoader.load_weights_and_postprocess(
                    model, weights, target_device
                )

        for loader_class in (DefaultModelLoader, CustomModelLoader):
            with self.subTest(loader=loader_class.__name__):
                events = []
                loader = object.__new__(loader_class)
                loader.load_config = object()
                model = Mock(quant_config=None)
                model.eval.return_value = model
                model.load_weights.side_effect = lambda weights: events.append(
                    ("load", list(weights))
                )
                module = Mock()
                module.quant_method.process_weights_after_loading.side_effect = (
                    lambda _: events.append("postprocess")
                )
                model.named_modules.return_value = [("layer", module)]
                model_config = SimpleNamespace(modelopt_quant=None, dtype=torch.float32)
                resolved_source = SimpleNamespace(source=object())

                with (
                    patch.object(loader_mod, "is_cuda_alike", return_value=False),
                    patch.object(
                        loader_mod, "_get_quantization_config", return_value=None
                    ),
                    patch.object(loader_mod, "_initialize_model", return_value=model),
                    patch.object(
                        loader_mod,
                        "device_loading_context",
                        side_effect=lambda *_: nullcontext(),
                    ),
                    patch.object(
                        loader, "_get_all_weights", return_value=iter([("direct", 1)])
                    ),
                    patch.object(
                        loader,
                        "_get_weights_iterator",
                        return_value=iter([("deferred", 2)]),
                    ) as get_weights,
                ):
                    self.assertIs(
                        loader.load_model(
                            model_config=model_config,
                            device_config=SimpleNamespace(device="cpu"),
                        ),
                        model,
                    )
                    loader.commit_model_weights(
                        model=model,
                        model_config=model_config,
                        resolved_sources=(resolved_source,),
                        target_device=torch.device("cpu"),
                        startup_prefetch_active=True,
                    )

                expected = []
                for weights in ([("direct", 1)], [("deferred", 2)]):
                    if loader_class is CustomModelLoader:
                        expected.append("override")
                    expected.extend([("load", weights), "postprocess"])
                self.assertEqual(events, expected)
                get_weights.assert_called_once_with(
                    resolved_source.source,
                    resolved_source=resolved_source,
                    startup_prefetch_started=True,
                    startup_prefetch_active=True,
                )


class TestModelOptLoaderSelection(CustomTestCase):
    def test_explicit_shard_formats_override_modelopt_loader_selection(self):
        """ModelOpt auto-selection must not intercept processed-shard formats."""
        for quantization in (
            "modelopt",
            "modelopt_fp8",
            "modelopt_fp4",
            "modelopt_mixed",
        ):
            for load_format, expected_loader in (
                (LoadFormat.SHARDED_STATE, loader_mod.ShardedStateLoader),
                (LoadFormat.PRESHARDED, loader_mod.PreshardedModelLoader),
            ):
                with self.subTest(quantization=quantization, load_format=load_format):
                    model_config = SimpleNamespace(
                        quantization=quantization, _is_already_quantized=lambda: True
                    )
                    loader = loader_mod.get_model_loader(
                        LoadConfig(load_format=load_format), model_config
                    )
                    self.assertIsInstance(loader, expected_loader)

    def test_shard_selection_preserves_modelopt_workflows(self):
        """Raw sources need calibration; processed shards do not, even with export."""
        from transformers import PretrainedConfig

        from sglang.srt.configs.model_config import ModelConfig

        with tempfile.TemporaryDirectory() as directory:
            config = ModelConfig.__new__(ModelConfig)
            config.model_path = directory
            config.revision = None
            config.quantization = "modelopt_fp8"
            for serialized, workflow, (load_format, shard_loader) in product(
                (False, True),
                (
                    None,
                    "modelopt_export_path",
                    "modelopt_checkpoint_restore_path",
                    "modelopt_checkpoint_save_path",
                ),
                (
                    (LoadFormat.SHARDED_STATE, loader_mod.ShardedStateLoader),
                    (LoadFormat.PRESHARDED, loader_mod.PreshardedModelLoader),
                ),
            ):
                with self.subTest(
                    serialized=serialized, workflow=workflow, format=load_format
                ):
                    # Use the real checkpoint-metadata detector, not a boolean stub.
                    config.hf_config = PretrainedConfig()
                    if serialized:
                        config.hf_config.quantization_config = {
                            "quant_method": "modelopt",
                            "quant_algo": "FP8",
                        }
                    kwargs = (
                        {workflow: os.path.join(directory, "out")} if workflow else {}
                    )
                    loader = loader_mod.get_model_loader(
                        LoadConfig(load_format=load_format, **kwargs), config
                    )
                    self.assertIsInstance(
                        loader, shard_loader if serialized else ModelOptModelLoader
                    )

    def test_nested_metadata_matches_quant_config_loading(self):
        """Text-only quant metadata must not send processed shards to calibration."""
        from transformers import PretrainedConfig

        from sglang.srt.configs.model_config import ModelConfig
        from sglang.srt.model_loader.weight_utils import get_quant_config

        with tempfile.TemporaryDirectory() as directory:
            config = ModelConfig.__new__(ModelConfig)
            config.model_path = directory
            config.revision = None
            config.quantization = "modelopt_fp8"
            config.is_draft_model = False
            config.hf_config = PretrainedConfig(
                text_config=PretrainedConfig(
                    quantization_config={
                        "quant_method": "modelopt",
                        "quant_algo": "FP8",
                    }
                )
            )
            quant_config = get_quant_config(config, LoadConfig(), {})
            self.assertTrue(quant_config.is_checkpoint_fp8_serialized)
            for load_format, expected in (
                (LoadFormat.SHARDED_STATE, loader_mod.ShardedStateLoader),
                (LoadFormat.PRESHARDED, loader_mod.PreshardedModelLoader),
            ):
                with self.subTest(load_format=load_format):
                    loader = loader_mod.get_model_loader(
                        LoadConfig(load_format=load_format), config
                    )
                    self.assertIsInstance(loader, expected)

    def test_shard_selection_uses_checkpoint_revision(self):
        """A pinned cached export must agree with config parsing, not query main."""
        from transformers import PretrainedConfig

        from sglang.srt.configs.model_config import ModelConfig

        with (
            tempfile.TemporaryDirectory() as cache,
            patch("huggingface_hub.constants.HF_HUB_CACHE", cache),
            patch("huggingface_hub.constants.HF_HUB_OFFLINE", True),
        ):
            commit = "a" * 40
            repo_cache = os.path.join(cache, "models--test-org--fp8-model")
            snapshot = os.path.join(repo_cache, "snapshots", commit)
            os.makedirs(snapshot)
            with open(os.path.join(snapshot, "hf_quant_config.json"), "w") as f:
                json.dump({"quantization": {"quant_algo": "FP8"}}, f)
            os.makedirs(os.path.join(repo_cache, "refs"))
            with open(os.path.join(repo_cache, "refs", "fp8-export"), "w") as f:
                f.write(commit)

            config = ModelConfig.__new__(ModelConfig)
            config.model_path = "test-org/fp8-model"
            config.quantization = "modelopt_fp8"
            config.hf_config = PretrainedConfig()
            for revision, serialized in (
                (commit, True),
                ("fp8-export", True),
                (None, False),
            ):
                config.revision = revision
                parsed = config._parse_quant_hf_config()
                self.assertEqual(parsed is not None, serialized)
                for load_format, shard_loader in (
                    (LoadFormat.SHARDED_STATE, loader_mod.ShardedStateLoader),
                    (LoadFormat.PRESHARDED, loader_mod.PreshardedModelLoader),
                ):
                    with self.subTest(revision=revision, load_format=load_format):
                        loader = loader_mod.get_model_loader(
                            LoadConfig(load_format=load_format), config
                        )
                        self.assertIsInstance(
                            loader, shard_loader if serialized else ModelOptModelLoader
                        )

            # A cache miss online must ask the Hub about the same revision too.
            config.revision = "remote-export"
            with (
                self.subTest(online=True),
                patch("huggingface_hub.constants.HF_HUB_OFFLINE", False),
                patch(
                    "huggingface_hub.HfApi.file_exists",
                    side_effect=lambda *args, revision=None: (
                        revision == "remote-export"
                    ),
                ),
            ):
                self.assertIsInstance(
                    loader_mod.get_model_loader(
                        LoadConfig(load_format=LoadFormat.SHARDED_STATE), config
                    ),
                    loader_mod.ShardedStateLoader,
                )

    def test_every_modelopt_quantization_selects_the_modelopt_loader(self):
        """Without an explicit shard format, retain the ModelOpt loader."""
        for quantization in (
            "modelopt",
            "modelopt_fp8",
            "modelopt_fp4",
            "modelopt_mixed",
        ):
            with self.subTest(quantization=quantization):
                model_config = SimpleNamespace(
                    quantization=quantization, _is_already_quantized=lambda: True
                )
                self.assertIsInstance(
                    loader_mod.get_model_loader(LoadConfig(), model_config),
                    ModelOptModelLoader,
                )


class TestModelOptFp8ProcessedShards(CustomTestCase):
    @staticmethod
    def _model(is_gated, intermediate):
        from sglang.srt.layers.moe import MoeRunnerBackend
        from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
        from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp8MoEMethod

        model = torch.nn.Module()
        layer = model.experts = torch.nn.Module()
        layer.moe_runner_config = MoeRunnerConfig(is_gated=is_gated)
        layer.intermediate_size_per_partition = intermediate
        num_parts = 2 if is_gated else 1
        shapes = {
            "w13_weight": (2, num_parts * intermediate, 16),
            "w2_weight": (2, 16, intermediate),
        }
        for name, shape in shapes.items():
            values = (torch.arange(torch.Size(shape).numel()) % 31 + 1).reshape(shape)
            layer.register_parameter(
                name,
                torch.nn.Parameter(values.to(torch.float8_e4m3fn), requires_grad=False),
            )
        # Processed shards already have per-expert weight scales. These also
        # let the real post-load method run without GPU requantization kernels.
        for name in ("w13_weight_scale", "w2_weight_scale"):
            layer.register_parameter(
                name, torch.nn.Parameter(torch.tensor([0.25, 0.5]), requires_grad=False)
            )
        for name in ("w13_input_scale", "w2_input_scale"):
            layer.register_parameter(
                name, torch.nn.Parameter(torch.tensor(0.125), requires_grad=False)
            )
        layer.quant_method = ModelOptFp8MoEMethod.__new__(ModelOptFp8MoEMethod)
        layer.quant_method._moe_runner_backend = MoeRunnerBackend.TRITON
        model.load_weights = lambda weights: model.load_state_dict(dict(weights))
        return model

    @staticmethod
    def _load(model, state):
        from safetensors.torch import save_file

        from sglang.srt.runtime_context import get_parallel

        with tempfile.TemporaryDirectory() as directory:
            save_file(state, os.path.join(directory, "model-rank-0-part-0.safetensors"))
            model_config = SimpleNamespace(
                model_path=directory,
                revision=None,
                dtype=torch.float32,
                quantization="modelopt_fp8",
                _is_already_quantized=lambda: True,
                is_lm_only=False,
            )
            loader = loader_mod.get_model_loader(
                LoadConfig(load_format=LoadFormat.SHARDED_STATE), model_config
            )
            with (
                get_parallel().override(tp_rank=0, tp_size=1, pp_rank=0),
                patch.object(loader_mod, "_get_quantization_config", return_value=None),
                patch.object(loader_mod, "_initialize_model", return_value=model),
            ):
                return loader.load_model(
                    model_config=model_config,
                    device_config=SimpleNamespace(device="cpu"),
                )

    def test_legacy_shards_restore_each_projection_and_zero_tails(self):
        """A contiguous old W13 copy shifts the gate and contaminates the up tail."""
        for is_gated in (False, True):
            with self.subTest(is_gated=is_gated):
                model = self._model(is_gated, intermediate=232)
                state = {
                    name: value.clone() for name, value in model.state_dict().items()
                }
                for param in model.parameters():
                    param.data.fill_(float("nan"))
                expected = dict(state)
                w13 = torch.zeros(2, (2 if is_gated else 1) * 240, 16)
                w13[:, :232] = state["experts.w13_weight"][:, :232].float()
                if is_gated:
                    w13[:, 240:472] = state["experts.w13_weight"][:, 232:].float()
                w2 = torch.zeros(2, 16, 240)
                w2[:, :, :232] = state["experts.w2_weight"].float()
                expected.update({"experts.w13_weight": w13, "experts.w2_weight": w2})
                loaded = self._load(model, state)
                for name, value in loaded.state_dict().items():
                    torch.testing.assert_close(
                        value.float(), expected[name].float(), rtol=0, atol=0
                    )
                self.assertEqual(loaded.experts.intermediate_size_per_partition, 232)

    def test_padded_and_aligned_shards_round_trip(self):
        for is_gated in (False, True):
            for intermediate in (232, 240):
                with self.subTest(is_gated=is_gated, intermediate=intermediate):
                    source = self._model(is_gated, intermediate)
                    source.experts.quant_method.process_weights_after_loading(
                        source.experts
                    )
                    state = source.state_dict()
                    destination = self._model(is_gated, intermediate)
                    for param in destination.parameters():
                        param.data.fill_(float("nan"))
                    loaded = self._load(destination, state)
                    for name, value in loaded.state_dict().items():
                        torch.testing.assert_close(
                            value.float(), state[name].float(), rtol=0, atol=0
                        )

    def test_unrelated_w13_keeps_existing_copy_behavior(self):
        # The same names and shapes on a non-ModelOpt layer must not trigger
        # projection-aware copying or change the existing padding contents.
        model = torch.nn.Module()
        model.experts = torch.nn.Module()
        model.experts.w13_weight = torch.nn.Parameter(
            torch.full((2, 480, 16), -1.0), requires_grad=False
        )
        source = torch.arange(2 * 464 * 16).reshape(2, 464, 16).float()
        loaded = self._load(model, {"experts.w13_weight": source})
        expected = torch.full((2, 480, 16), -1.0)
        expected[:, :464] = source
        torch.testing.assert_close(loaded.experts.w13_weight, expected, rtol=0, atol=0)

    def test_presharded_factory_loads_checkpoint_then_reuses_processed_cache(self):
        """Both cold and cached startup must use the explicit presharded loader."""
        from safetensors.torch import save_file

        from sglang.srt.layers.moe import MoeRunnerBackend
        from sglang.srt.runtime_context import get_context, get_flags, get_parallel

        def initialize_model(*_args):
            model = self._model(is_gated=True, intermediate=232)
            for param in model.parameters():
                param.data.fill_(float("nan"))
            return model

        with (
            tempfile.TemporaryDirectory() as directory,
            get_context().override_server_args(model_path=directory, device="cpu"),
            get_flags().moe.override(runner_backend=MoeRunnerBackend.TRITON),
            get_parallel().override(
                tp_rank=0, tp_size=1, pp_rank=0, pp_size=1, world_group=None
            ),
            patch.object(loader_mod, "is_cuda_alike", return_value=False),
            patch.object(loader_mod, "_get_quantization_config", return_value=None),
            patch.object(loader_mod, "_initialize_model", side_effect=initialize_model),
        ):
            model_config = SimpleNamespace(
                model_path=directory,
                revision=None,
                dtype=torch.float32,
                quantization="modelopt_fp8",
                _is_already_quantized=lambda: True,
                is_draft_model=False,
                hf_config=SimpleNamespace(),
            )
            checkpoint = os.path.join(directory, "model.safetensors")
            source = self._model(is_gated=True, intermediate=232)
            save_file(source.state_dict(), checkpoint)
            source.experts.quant_method.process_weights_after_loading(source.experts)
            expected = source.state_dict()

            for cached in (False, True):
                with self.subTest(cached=cached):
                    loader = loader_mod.get_model_loader(
                        LoadConfig(load_format=LoadFormat.PRESHARDED), model_config
                    )
                    loaded = loader.load_model(
                        model_config=model_config,
                        device_config=SimpleNamespace(device="cpu"),
                    )
                    for name, value in loaded.state_dict().items():
                        torch.testing.assert_close(
                            value.float(), expected[name].float(), rtol=0, atol=0
                        )
                    # A second startup must succeed without the original checkpoint.
                    if not cached:
                        os.unlink(checkpoint)

    def test_copy_helper_clears_preexisting_padding(self):
        # Do not rely on post-load allocation having initialized the tails.
        for split_dim, num_parts in ((1, 1), (1, 2), (2, 1)):
            with self.subTest(split_dim=split_dim, num_parts=num_parts):
                shape = (2, num_parts * 232, 16) if split_dim == 1 else (2, 16, 232)
                padded_shape = (
                    (2, num_parts * 240, 16) if split_dim == 1 else (2, 16, 240)
                )
                source = torch.ones(shape, dtype=torch.float8_e4m3fn)
                destination = torch.full(padded_shape, float("nan"), dtype=source.dtype)
                loader_mod.ShardedStateLoader._copy_padded_shard(
                    destination=destination,
                    source=source,
                    original_shape=source.shape,
                    split_dim=split_dim,
                    num_parts=num_parts,
                )
                expected = torch.zeros(padded_shape)
                if split_dim == 1:
                    expected[:, :232] = 1
                    if num_parts == 2:
                        expected[:, 240:472] = 1
                else:
                    expected[:, :, :232] = 1
                torch.testing.assert_close(
                    destination.float(), expected, rtol=0, atol=0
                )

    def test_unexpected_legacy_shape_is_rejected(self):
        for name in ("w13_weight", "w2_weight"):
            with self.subTest(name=name):
                model = self._model(is_gated=True, intermediate=232)
                state = {
                    name: value.clone() for name, value in model.state_dict().items()
                }
                key = f"experts.{name}"
                state[key] = state[key][:, :, :-1].contiguous()
                with self.assertRaisesRegex(ValueError, "processed shard shape"):
                    self._load(model, state)


class TestGGUFConfigIsolation(CustomTestCase):
    """Config isolation for nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB."""

    def test_gemma4_name_mapping_does_not_select_a_transformers_attention_backend(self):
        from types import SimpleNamespace

        from transformers import Gemma4TextConfig

        from sglang.srt.model_loader.loader import GGUFModelLoader

        config = Gemma4TextConfig(
            vocab_size=32,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=6,
            num_kv_shared_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            global_head_dim=16,
            hidden_size_per_layer_input=0,
            per_layer_config=None,
        )
        before = config._attn_implementation
        loader = GGUFModelLoader.__new__(GGUFModelLoader)
        names = loader._get_gguf_weights_map(SimpleNamespace(hf_config=config))
        self.assertEqual(names["token_embd.weight"], "model.embed_tokens.weight")
        self.assertEqual(config._attn_implementation, before)
        self.assertEqual(config.num_kv_shared_layers, 2)
        self.assertEqual(
            names["blk.5.layer_output_scale.weight"], "model.layers.5.layer_scalar"
        )
        for projection in ("k", "v"):
            self.assertEqual(
                names[f"blk.5.attn_{projection}.weight"],
                f"model.layers.5.self_attn.{projection}_proj.weight",
            )


class TestStrictWeightLoadValidation(CustomTestCase):
    def setUp(self):
        from sglang.srt.environ import envs

        envs.SGLANG_DISABLE_STRICT_WEIGHT_LOAD.clear()
        self.addCleanup(envs.SGLANG_DISABLE_STRICT_WEIGHT_LOAD.clear)

    def _make_two_param_model(self, *, return_loaded=True):
        class _TwoParamModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight_a = torch.nn.Parameter(torch.zeros(2), requires_grad=False)
                self.weight_b = torch.nn.Parameter(torch.zeros(2), requires_grad=False)

            def load_weights(self, weights):
                params = dict(self.named_parameters())
                loaded = set()
                for name, tensor in weights:
                    params[name].data.copy_(tensor)
                    loaded.add(name)
                return loaded if return_loaded else None

        return _TwoParamModel()

    def test_default_strict_env_raises_and_disable_downgrades_to_warning(self):
        from sglang.srt.environ import envs
        from sglang.srt.model_loader.weight_validation import handle_unloaded_weights

        self.assertFalse(envs.SGLANG_DISABLE_STRICT_WEIGHT_LOAD.get())

        with self.assertRaisesRegex(
            RuntimeError,
            r"Some weights are not initialized from checkpoints.*missing\.weight.*"
            r"SGLANG_DISABLE_STRICT_WEIGHT_LOAD=true",
        ):
            handle_unloaded_weights({"missing.weight"})

        with envs.SGLANG_DISABLE_STRICT_WEIGHT_LOAD.override(True):
            with self.assertLogs(
                "sglang.srt.model_loader.weight_validation", level="WARNING"
            ) as logs:
                handle_unloaded_weights({"missing.weight"})
        self.assertTrue(
            any("missing.weight" in line for line in logs.output), logs.output
        )

    def test_loader_fallback_validates_returned_loaded_params(self):
        from sglang.srt.environ import envs

        with patch.object(loader_mod, "is_cuda_alike", return_value=False):
            model = self._make_two_param_model()
            with self.assertRaisesRegex(RuntimeError, "weight_b"):
                DefaultModelLoader.load_weights_only(
                    model, [("weight_a", torch.ones(2))], torch.device("cpu")
                )

            model = self._make_two_param_model()
            with envs.SGLANG_DISABLE_STRICT_WEIGHT_LOAD.override(True):
                with self.assertLogs(
                    "sglang.srt.model_loader.weight_validation", level="WARNING"
                ) as logs:
                    DefaultModelLoader.load_weights_only(
                        model, [("weight_a", torch.ones(2))], torch.device("cpu")
                    )
            self.assertTrue(
                any("weight_b" in line for line in logs.output), logs.output
            )

            model = self._make_two_param_model()
            DefaultModelLoader.load_weights_only(
                model,
                [("weight_a", torch.ones(2)), ("weight_b", torch.ones(2))],
                torch.device("cpu"),
            )

            # Models returning None must not raise under the loader fallback.
            none_model = self._make_two_param_model(return_loaded=False)
            DefaultModelLoader.load_weights_only(
                none_model, [("weight_a", torch.ones(2))], torch.device("cpu")
            )

    def test_loader_fallback_skips_expected_non_checkpoint_params_and_draft_shared(
        self,
    ):
        from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8MoEMethod
        from sglang.srt.model_loader.weight_validation import (
            weight_load_validation_scope,
        )

        class _QuantAndTiedModel(torch.nn.Module):
            def __init__(self, *, tie_head: bool):
                super().__init__()
                self.embed_tokens = torch.nn.Linear(2, 2, bias=False)
                if tie_head:
                    self.lm_head = self.embed_tokens
                else:
                    self.lm_head = torch.nn.Linear(2, 2, bias=False)
                self.k_scale = torch.nn.Parameter(torch.tensor(-1.0))
                self.k_scale._skip_weight_check = True
                self.w13_blockscale_swizzled = torch.nn.Parameter(torch.empty(1))

                self.experts = torch.nn.Module()
                fp8_method = Fp8MoEMethod.__new__(Fp8MoEMethod)
                fp8_method.quant_config = Fp8Config(
                    is_checkpoint_fp8_serialized=False,
                )
                fp8_method.block_quant = False
                fp8_method.is_fp4_expert = False
                self.experts.quant_method = fp8_method
                self.experts.w13_weight = torch.nn.Parameter(
                    torch.zeros(1), requires_grad=False
                )
                self.experts.w2_weight = torch.nn.Parameter(
                    torch.zeros(1), requires_grad=False
                )
                self.experts.w13_weight_scale = torch.nn.Parameter(
                    torch.ones(1), requires_grad=False
                )
                self.experts.w2_weight_scale = torch.nn.Parameter(
                    torch.ones(1), requires_grad=False
                )
                self.experts.w13_weight_scale1 = torch.nn.Parameter(
                    torch.ones(1), requires_grad=False
                )

                self.mxfp8_experts = torch.nn.Module()
                mxfp8_method = Fp8MoEMethod.__new__(Fp8MoEMethod)
                mxfp8_method.quant_config = Fp8Config(
                    is_checkpoint_fp8_serialized=False,
                    use_mxfp8=True,
                )
                mxfp8_method.block_quant = True
                mxfp8_method.is_fp4_expert = False
                self.mxfp8_experts.quant_method = mxfp8_method
                self.mxfp8_experts.w13_weight = torch.nn.Parameter(
                    torch.zeros(1), requires_grad=False
                )
                self.mxfp8_experts.w2_weight = torch.nn.Parameter(
                    torch.zeros(1), requires_grad=False
                )
                self.mxfp8_experts.w13_weight_scale_inv = torch.nn.Parameter(
                    torch.ones(1), requires_grad=False
                )
                self.mxfp8_experts.w2_weight_scale_inv = torch.nn.Parameter(
                    torch.ones(1), requires_grad=False
                )

            def load_weights(self, weights):
                loaded = set()
                params = dict(self.named_parameters(remove_duplicate=False))
                for name, tensor in weights:
                    params[name].data.copy_(tensor)
                    loaded.add(name)
                return loaded

        expert_weights = [
            ("experts.w13_weight", torch.ones(1)),
            ("experts.w2_weight", torch.ones(1)),
            ("mxfp8_experts.w13_weight", torch.ones(1)),
            ("mxfp8_experts.w2_weight", torch.ones(1)),
        ]
        with patch.object(loader_mod, "is_cuda_alike", return_value=False):
            tied_model = _QuantAndTiedModel(tie_head=True)
            # Only one alias ("lm_head.weight") is recorded; the tied
            # embed_tokens.weight shares identity and must count as loaded.
            DefaultModelLoader.load_weights_only(
                tied_model,
                [("lm_head.weight", torch.ones(2, 2)), *expert_weights],
                torch.device("cpu"),
            )

            # Missing source expert weight must still fail even on online FP8.
            missing_expert = _QuantAndTiedModel(tie_head=True)
            with self.assertRaisesRegex(RuntimeError, "experts.w2_weight"):
                DefaultModelLoader.load_weights_only(
                    missing_expert,
                    [
                        ("lm_head.weight", torch.ones(2, 2)),
                        ("experts.w13_weight", torch.ones(1)),
                    ],
                    torch.device("cpu"),
                )

            untied_model = _QuantAndTiedModel(tie_head=False)
            with self.assertRaisesRegex(RuntimeError, "lm_head.weight"):
                DefaultModelLoader.load_weights_only(
                    untied_model,
                    [("embed_tokens.weight", torch.ones(2, 2)), *expert_weights],
                    torch.device("cpu"),
                )

            draft_model = _QuantAndTiedModel(tie_head=False)
            with weight_load_validation_scope(is_draft_model=True):
                DefaultModelLoader.load_weights_only(
                    draft_model, expert_weights, torch.device("cpu")
                )

    def test_self_checked_model_and_partial_update_context_suppress_fallback(self):
        from sglang.srt.model_loader.weight_validation import (
            allow_partial_weight_load,
            handle_unloaded_weights,
        )

        class _CustomSkipModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(2), requires_grad=False)
                self.lm_head = torch.nn.Parameter(torch.zeros(2), requires_grad=False)

            def load_weights(self, weights):
                loaded = set()
                for name, tensor in weights:
                    if name == "weight":
                        self.weight.data.copy_(tensor)
                        loaded.add(name)
                unloaded = {n for n, _ in self.named_parameters()} - loaded
                unloaded.discard("lm_head")
                handle_unloaded_weights(unloaded, model=self)
                return loaded

        with patch.object(loader_mod, "is_cuda_alike", return_value=False):
            custom = _CustomSkipModel()
            DefaultModelLoader.load_weights_only(
                custom, [("weight", torch.ones(2))], torch.device("cpu")
            )

            partial_model = self._make_two_param_model()
            with allow_partial_weight_load():
                DefaultModelLoader.load_weights_only(
                    partial_model, [("weight_a", torch.ones(2))], torch.device("cpu")
                )

    def test_mamba2_and_gemma4_unloaded_checks_follow_strict_env(self):
        from sglang.srt.environ import envs
        from sglang.srt.models.gemma4_causal import Gemma4ForCausalLM
        from sglang.srt.models.mamba2 import Mamba2ForCausalLM

        mamba = Mamba2ForCausalLM.__new__(Mamba2ForCausalLM)
        torch.nn.Module.__init__(mamba)
        mamba.model = torch.nn.Module()
        mamba.model.norm = torch.nn.Module()
        mamba.model.norm.weight = torch.nn.Parameter(
            torch.zeros(4), requires_grad=False
        )
        mamba.lm_head = torch.nn.Module()
        mamba.lm_head.weight = torch.nn.Parameter(
            torch.zeros(2, 4), requires_grad=False
        )

        with self.assertRaisesRegex(RuntimeError, "lm_head.weight"):
            mamba.load_weights([("model.norm.weight", torch.ones(4))])

        with envs.SGLANG_DISABLE_STRICT_WEIGHT_LOAD.override(True):
            with self.assertLogs("sglang.srt.models.mamba2", level="WARNING") as logs:
                mamba.load_weights([("model.norm.weight", torch.ones(4))])
        self.assertTrue(
            any("lm_head.weight" in line for line in logs.output), logs.output
        )

        gemma = Gemma4ForCausalLM.__new__(Gemma4ForCausalLM)
        torch.nn.Module.__init__(gemma)
        gemma.config = SimpleNamespace(
            tie_word_embeddings=False,
            num_experts=0,
            layer_types=[],
        )
        gemma.pp_group = SimpleNamespace(
            world_size=1, is_first_rank=True, is_last_rank=True
        )
        gemma.model = torch.nn.Module()
        gemma.model.start_layer = 0
        gemma.model.end_layer = 0
        gemma.model.norm = torch.nn.Module()
        gemma.model.norm.weight = torch.nn.Parameter(
            torch.zeros(4), requires_grad=False
        )
        gemma.model.register_buffer("persistent_buf", torch.zeros(2), persistent=True)
        gemma.model.register_buffer("ephemeral_buf", torch.zeros(2), persistent=False)
        gemma.lm_head = torch.nn.Module()
        gemma.lm_head.weight = torch.nn.Parameter(
            torch.zeros(2, 4), requires_grad=False
        )

        # Unloaded buffers alone must not trigger strict failure.
        gemma.load_weights(
            [
                ("model.norm.weight", torch.ones(4)),
                ("lm_head.weight", torch.ones(2, 4)),
            ]
        )

        # Missing a real parameter must raise under default strict mode and warn
        # when disabled.
        with self.assertRaisesRegex(
            RuntimeError, r"Some weights are not initialized from checkpoints.*lm_head"
        ):
            gemma.load_weights([("model.norm.weight", torch.ones(4))])

        with envs.SGLANG_DISABLE_STRICT_WEIGHT_LOAD.override(True):
            with self.assertLogs(
                "sglang.srt.models.gemma4_causal", level="WARNING"
            ) as logs:
                gemma.load_weights([("model.norm.weight", torch.ones(4))])
        self.assertTrue(
            any("lm_head.weight" in line for line in logs.output), logs.output
        )

    def test_nvfp4_online_and_modelopt_fp4_derived_weight_coverage(self):
        from sglang.srt.layers.moe.utils import MoeRunnerBackend
        from sglang.srt.layers.quantization.modelopt_quant import (
            ModelOptFp4LinearMethod,
            ModelOptNvFp4A16LinearMethod,
            ModelOptNvFp4FusedMoEMethod,
        )
        from sglang.srt.layers.quantization.nvfp4_online import (
            ModelOptNvFp4OnlineFusedMoEMethod,
        )
        from sglang.srt.model_loader.weight_validation import (
            handle_unloaded_weights,
            validate_model_loaded_weights,
        )

        def _make_nvfp4_moe_model(
            *,
            online: bool,
            fp8_source: bool = False,
            per_token: bool = False,
            backend: MoeRunnerBackend = MoeRunnerBackend.FLASHINFER_TRTLLM,
        ):
            model = torch.nn.Module()
            experts = torch.nn.Module()
            if online:
                qm = ModelOptNvFp4OnlineFusedMoEMethod.__new__(
                    ModelOptNvFp4OnlineFusedMoEMethod
                )
            else:
                qm = ModelOptNvFp4FusedMoEMethod.__new__(ModelOptNvFp4FusedMoEMethod)
            qm.quant_config = SimpleNamespace(
                is_checkpoint_fp8_serialized=fp8_source,
                use_per_token_activation=per_token,
            )
            qm._moe_runner_backend = backend
            experts.quant_method = qm
            for pname in (
                "w13_weight",
                "w2_weight",
                "w13_weight_scale",
                "w2_weight_scale",
                "w13_weight_scale_2",
                "w2_weight_scale_2",
                "w13_input_scale",
                "w2_input_scale",
            ):
                experts.register_parameter(
                    pname, torch.nn.Parameter(torch.zeros(1), requires_grad=False)
                )
            if fp8_source:
                experts.register_parameter(
                    "w13_weight_scale_inv",
                    torch.nn.Parameter(torch.empty(0), requires_grad=False),
                )
                experts.register_parameter(
                    "w2_weight_scale_inv",
                    torch.nn.Parameter(torch.empty(0), requires_grad=False),
                )
            model.experts = experts
            return model

        # 1. nvfp4_online with complete FP8 checkpoint (weight_scale_inv).
        fp8_online = _make_nvfp4_moe_model(online=True, fp8_source=True, per_token=True)
        fp8_loaded = {
            "experts.w13_weight",
            "experts.w13_weight_scale_inv",
            "experts.w2_weight",
            "experts.w2_weight_scale_inv",
        }
        validate_model_loaded_weights(fp8_online, fp8_loaded)
        params_dict = dict(fp8_online.named_parameters())
        handle_unloaded_weights(
            params_dict.keys() - fp8_loaded,
            model=fp8_online,
            params_dict=params_dict,
        )

        # 2. nvfp4_online with complete FP8 checkpoint using weight_scale.
        fp8_scale_loaded = {
            "experts.w13_weight",
            "experts.w13_weight_scale",
            "experts.w2_weight",
            "experts.w2_weight_scale",
        }
        validate_model_loaded_weights(fp8_online, fp8_scale_loaded)
        handle_unloaded_weights(
            params_dict.keys() - fp8_scale_loaded,
            model=fp8_online,
            params_dict=params_dict,
        )

        # 3. nvfp4_online with broken FP8 checkpoint missing w13 FP8 scale must fail.
        broken_fp8 = {
            "experts.w13_weight",
            "experts.w2_weight",
            "experts.w2_weight_scale_inv",
        }
        with self.assertRaisesRegex(RuntimeError, "experts.w13_weight_scale"):
            validate_model_loaded_weights(fp8_online, broken_fp8)
        with self.assertRaisesRegex(RuntimeError, "experts.w13_weight_scale"):
            handle_unloaded_weights(
                params_dict.keys() - broken_fp8,
                model=fp8_online,
                params_dict=params_dict,
            )

        # 4. nvfp4_online / online modelopt_fp4 with BF16 checkpoint.
        bf16_online = _make_nvfp4_moe_model(
            online=True, fp8_source=False, per_token=False
        )
        validate_model_loaded_weights(
            bf16_online, {"experts.w13_weight", "experts.w2_weight"}
        )
        with self.assertRaisesRegex(RuntimeError, "experts.w2_weight"):
            validate_model_loaded_weights(bf16_online, {"experts.w13_weight"})

        # 5. Serialized modelopt_fp4 must still fail on missing w2_weight_scale_2
        #    and on missing static input_scale, while allowing W4A16/per-token input_scale.
        serialized_static = _make_nvfp4_moe_model(
            online=False,
            fp8_source=False,
            per_token=False,
            backend=MoeRunnerBackend.FLASHINFER_TRTLLM,
        )
        all_serialized = {n for n, _ in serialized_static.named_parameters()}
        with self.assertRaisesRegex(RuntimeError, "experts.w2_weight_scale_2"):
            validate_model_loaded_weights(
                serialized_static, all_serialized - {"experts.w2_weight_scale_2"}
            )
        with self.assertRaisesRegex(RuntimeError, "experts.w13_input_scale"):
            validate_model_loaded_weights(
                serialized_static, all_serialized - {"experts.w13_input_scale"}
            )

        serialized_marlin = _make_nvfp4_moe_model(
            online=False,
            fp8_source=False,
            per_token=False,
            backend=MoeRunnerBackend.MARLIN,
        )
        validate_model_loaded_weights(
            serialized_marlin,
            all_serialized - {"experts.w13_input_scale", "experts.w2_input_scale"},
        )

        # 6. Linear NVFP4 methods: W4A16/NVFP4A16 exempt dummy input_scale, W4A4 enforces it.
        a16_model = torch.nn.Module()
        a16_linear = torch.nn.Module()
        a16_linear.quant_method = ModelOptNvFp4A16LinearMethod.__new__(
            ModelOptNvFp4A16LinearMethod
        )
        for pname in ("weight", "weight_scale", "weight_scale_2", "input_scale"):
            a16_linear.register_parameter(
                pname, torch.nn.Parameter(torch.zeros(1), requires_grad=False)
            )
        a16_model.proj = a16_linear
        validate_model_loaded_weights(
            a16_model, {"proj.weight", "proj.weight_scale", "proj.weight_scale_2"}
        )
        with self.assertRaisesRegex(RuntimeError, "proj.weight_scale_2"):
            validate_model_loaded_weights(
                a16_model, {"proj.weight", "proj.weight_scale"}
            )

        fp4_linear_model = torch.nn.Module()
        fp4_linear = torch.nn.Module()
        fp4_qm = ModelOptFp4LinearMethod.__new__(ModelOptFp4LinearMethod)
        fp4_qm.quant_mode = "w4a16"
        fp4_linear.quant_method = fp4_qm
        for pname in ("weight", "weight_scale", "weight_scale_2", "input_scale"):
            fp4_linear.register_parameter(
                pname, torch.nn.Parameter(torch.zeros(1), requires_grad=False)
            )
        fp4_linear_model.proj = fp4_linear
        validate_model_loaded_weights(
            fp4_linear_model,
            {"proj.weight", "proj.weight_scale", "proj.weight_scale_2"},
        )
        fp4_qm.quant_mode = "w4a4"
        with patch(
            "sglang.srt.layers.quantization.modelopt_quant.get_fp4_gemm_runner_backend",
            return_value=SimpleNamespace(is_marlin=lambda: False),
        ):
            with self.assertRaisesRegex(RuntimeError, "proj.input_scale"):
                validate_model_loaded_weights(
                    fp4_linear_model,
                    {"proj.weight", "proj.weight_scale", "proj.weight_scale_2"},
                )

    def test_derived_quant_methods_across_mxfp4_quark_ct_gptq_humming_modelslim(self):
        from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
            CompressedTensorsFusedMoEMethod,
        )
        from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w4a16_mxfp4_moe import (
            CompressedTensorsW4A16Mxfp4MoE,
        )
        from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16_moe import (
            CompressedTensorsWNA16MoE,
        )
        from sglang.srt.layers.quantization.fp8 import Fp8Config
        from sglang.srt.layers.quantization.gptq.gptq import GPTQMarlinMoEMethod
        from sglang.srt.layers.quantization.gptq.schemes.gptq_moe import (
            GPTQMarlinMoEScheme,
        )
        from sglang.srt.layers.quantization.humming import (
            HummingLinearMethod,
            HummingMoEMethod,
        )
        from sglang.srt.layers.quantization.modelslim.modelslim import (
            ModelSlimKVCacheMethod,
        )
        from sglang.srt.layers.quantization.modelslim.schemes.modelslim_q_fp8_dynamic_kv_fp8 import (
            ModelSlimQFP8DynamicKVFP8Scheme,
        )
        from sglang.srt.layers.quantization.moe_wna16 import MoeWNA16Method
        from sglang.srt.layers.quantization.mxfp4 import (
            Mxfp4DynamicQuantMoEMethod,
            Mxfp4MoEMethod,
            Mxfp4OnlineMoEMethod,
        )
        from sglang.srt.layers.quantization.quark.quark import (
            QuarkFusedMoEMethod,
            QuarkLinearMethod,
        )
        from sglang.srt.layers.quantization.quark.schemes.quark_w4a4_mxfp4 import (
            QuarkW4A4MXFP4,
        )
        from sglang.srt.layers.quantization.quark.schemes.quark_w4a4_mxfp4_moe import (
            QuarkW4A4MXFp4MoE,
        )
        from sglang.srt.layers.quantization.quark_int4fp8_moe import (
            QuarkInt4Fp8MoEMethod,
        )
        from sglang.srt.model_loader.weight_validation import (
            validate_model_loaded_weights,
        )

        def _mod_with_params(qm, param_names, *, scheme=None):
            m = torch.nn.Module()
            m.quant_method = qm
            if scheme is not None:
                m.scheme = scheme
            for p in param_names:
                m.register_parameter(
                    p, torch.nn.Parameter(torch.zeros(1), requires_grad=False)
                )
            root = torch.nn.Module()
            root.layer = m
            return root, m

        # MXFP4: CUDA zero-bias placeholders when with_bias=False; online & dynamic scales.
        root, m = _mod_with_params(
            Mxfp4MoEMethod.__new__(Mxfp4MoEMethod),
            (
                "w13_weight",
                "w2_weight",
                "w13_weight_scale",
                "w2_weight_scale",
                "w13_weight_bias",
                "w2_weight_bias",
            ),
        )
        m._has_checkpoint_bias = False
        base_mxfp4 = {
            "layer.w13_weight",
            "layer.w2_weight",
            "layer.w13_weight_scale",
            "layer.w2_weight_scale",
        }
        validate_model_loaded_weights(root, base_mxfp4)
        m._has_checkpoint_bias = True
        with self.assertRaisesRegex(RuntimeError, "w13_weight_bias"):
            validate_model_loaded_weights(root, base_mxfp4)

        root, m = _mod_with_params(
            Mxfp4OnlineMoEMethod.__new__(Mxfp4OnlineMoEMethod),
            ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"),
        )
        m._has_checkpoint_bias = False
        m._online_mxfp4_derived_scales = {"w13_weight_scale", "w2_weight_scale"}
        validate_model_loaded_weights(root, {"layer.w13_weight", "layer.w2_weight"})
        m._online_mxfp4_derived_scales = set()
        with self.assertRaisesRegex(RuntimeError, "w13_weight_scale"):
            validate_model_loaded_weights(root, {"layer.w13_weight", "layer.w2_weight"})

        root, _ = _mod_with_params(
            Mxfp4DynamicQuantMoEMethod.__new__(Mxfp4DynamicQuantMoEMethod),
            ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"),
        )
        validate_model_loaded_weights(root, {"layer.w13_weight", "layer.w2_weight"})

        # Quark: online BF16->MXFP4, online FP8->MXFP4, and QuarkInt4Fp8MoEMethod.
        q_lin_scheme = QuarkW4A4MXFP4.__new__(QuarkW4A4MXFP4)
        q_lin_scheme.dequantization_config = Fp8Config(
            is_checkpoint_fp8_serialized=True
        )
        root, m = _mod_with_params(
            QuarkLinearMethod.__new__(QuarkLinearMethod),
            ("weight", "weight_scale"),
            scheme=q_lin_scheme,
        )
        validate_model_loaded_weights(root, {"layer.weight", "layer.weight_scale_inv"})
        m.register_parameter(
            "weight_scale_inv", torch.nn.Parameter(torch.zeros(1), requires_grad=False)
        )
        with self.assertRaisesRegex(RuntimeError, "weight_scale_inv"):
            validate_model_loaded_weights(root, {"layer.weight"})

        q_moe_scheme = QuarkW4A4MXFp4MoE.__new__(QuarkW4A4MXFp4MoE)
        q_moe_scheme.dequantization_config = None
        q_moe_scheme.is_checkpoint_mxfp4_serialized = False
        root, _ = _mod_with_params(
            QuarkFusedMoEMethod.__new__(QuarkFusedMoEMethod),
            ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"),
            scheme=q_moe_scheme,
        )
        validate_model_loaded_weights(root, {"layer.w13_weight", "layer.w2_weight"})

        root, _ = _mod_with_params(
            QuarkInt4Fp8MoEMethod.__new__(QuarkInt4Fp8MoEMethod),
            (
                "w13_weight",
                "w2_weight",
                "w13_fp8_scale",
                "w2_fp8_scale",
                "w13_int4_scale",
                "w2_int4_scale",
            ),
        )
        validate_model_loaded_weights(root, {"layer.w13_weight", "layer.w2_weight"})

        # CompressedTensors: WNA16MoE (group vs non-group actorder) & W4A16Mxfp4MoE.
        ct_wna16 = CompressedTensorsWNA16MoE.__new__(CompressedTensorsWNA16MoE)
        ct_wna16.actorder = "group"
        root, _ = _mod_with_params(
            CompressedTensorsFusedMoEMethod.__new__(CompressedTensorsFusedMoEMethod),
            (
                "w13_weight_packed",
                "w2_weight_packed",
                "w13_weight_g_idx",
                "w2_weight_g_idx",
                "w13_g_idx_sort_indices",
                "w2_g_idx_sort_indices",
                "w13_weight_shape",
                "w2_weight_shape",
            ),
            scheme=ct_wna16,
        )
        validate_model_loaded_weights(
            root,
            {
                "layer.w13_weight_packed",
                "layer.w2_weight_packed",
                "layer.w13_weight_g_idx",
                "layer.w2_weight_g_idx",
            },
        )
        with self.assertRaisesRegex(RuntimeError, "w2_weight_g_idx"):
            validate_model_loaded_weights(
                root,
                {
                    "layer.w13_weight_packed",
                    "layer.w2_weight_packed",
                    "layer.w13_weight_g_idx",
                },
            )
        ct_wna16.actorder = None
        validate_model_loaded_weights(
            root, {"layer.w13_weight_packed", "layer.w2_weight_packed"}
        )

        ct_mxfp4 = CompressedTensorsW4A16Mxfp4MoE.__new__(
            CompressedTensorsW4A16Mxfp4MoE
        )
        ct_mxfp4.has_input_global_scale = True
        root, _ = _mod_with_params(
            CompressedTensorsFusedMoEMethod.__new__(CompressedTensorsFusedMoEMethod),
            (
                "w13_weight_packed",
                "w2_weight_packed",
                "w13_input_global_scale",
                "w2_input_global_scale",
            ),
            scheme=ct_mxfp4,
        )
        validate_model_loaded_weights(
            root, {"layer.w13_weight_packed", "layer.w2_weight_packed"}
        )

        # GPTQ Marlin MoE & MoeWNA16 GPTQ placeholders.
        gptq_scheme = GPTQMarlinMoEScheme.__new__(GPTQMarlinMoEScheme)
        gptq_scheme.quant_config = SimpleNamespace(desc_act=False)
        root, _ = _mod_with_params(
            GPTQMarlinMoEMethod.__new__(GPTQMarlinMoEMethod),
            (
                "w13_qweight",
                "w2_qweight",
                "w13_qzeros",
                "w2_qzeros",
                "w13_g_idx",
                "w2_g_idx",
                "w13_g_idx_sort_indices",
                "w2_g_idx_sort_indices",
            ),
            scheme=gptq_scheme,
        )
        validate_model_loaded_weights(root, {"layer.w13_qweight", "layer.w2_qweight"})
        gptq_scheme.quant_config = SimpleNamespace(desc_act=True)
        with self.assertRaisesRegex(RuntimeError, "w13_g_idx"):
            validate_model_loaded_weights(
                root, {"layer.w13_qweight", "layer.w2_qweight"}
            )

        wna16_qm = MoeWNA16Method.__new__(MoeWNA16Method)
        wna16_qm.quant_config = SimpleNamespace(
            linear_quant_method="gptq", has_zp=False
        )
        root, _ = _mod_with_params(
            wna16_qm,
            (
                "w13_qweight",
                "w2_qweight",
                "w13_g_idx",
                "w2_g_idx",
                "w13_qzeros",
                "w2_qzeros",
            ),
        )
        validate_model_loaded_weights(root, {"layer.w13_qweight", "layer.w2_qweight"})

        # Humming online quant + dummy linear weight, and ModelSlim KV cache scales.
        root, m = _mod_with_params(
            HummingLinearMethod.__new__(HummingLinearMethod),
            ("qweight", "weight", "weight_scale"),
        )
        m._has_dummy_weight = True
        m._online_quant_derived_params = {"weight_scale"}
        validate_model_loaded_weights(root, {"layer.qweight"})

        root, m = _mod_with_params(
            HummingMoEMethod.__new__(HummingMoEMethod),
            ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"),
        )
        m._online_quant_derived_params = {"w13_weight_scale", "w2_weight_scale"}
        validate_model_loaded_weights(root, {"layer.w13_weight", "layer.w2_weight"})

        ms_kv = ModelSlimQFP8DynamicKVFP8Scheme.__new__(ModelSlimQFP8DynamicKVFP8Scheme)
        root, m = _mod_with_params(
            ModelSlimKVCacheMethod.__new__(ModelSlimKVCacheMethod),
            ("fa_k_scale", "fa_k_offset"),
            scheme=ms_kv,
        )
        m.fa_k_scale.modelslim_loaded = False
        m.fa_k_offset.modelslim_loaded = False
        validate_model_loaded_weights(root, set())

    def test_partial_weight_update_ipc_and_custom_loader_exempt_strict_validation(self):
        from sglang.srt.model_executor.model_runner_components.weight_updater import (
            WeightUpdater,
        )
        from sglang.srt.model_loader.weight_validation import handle_unloaded_weights

        class _StrictModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight_a = torch.nn.Parameter(torch.zeros(2), requires_grad=False)
                self.weight_b = torch.nn.Parameter(torch.zeros(2), requires_grad=False)

            def load_weights(self, weights):
                params = dict(self.named_parameters())
                loaded = set()
                for name, tensor in weights:
                    params[name].data.copy_(tensor)
                    loaded.add(name)
                handle_unloaded_weights(
                    params.keys() - loaded, model=self, params_dict=params
                )
                return loaded

        strict_model = _StrictModel()
        # Direct partial load without allow_partial_weight_load must raise.
        with self.assertRaisesRegex(RuntimeError, "weight_b"):
            strict_model.load_weights([("weight_a", torch.ones(2))])

        # update_weights_from_tensor with a custom loader must allow partial batches.
        fake_runner = SimpleNamespace(model=strict_model)
        updater = SimpleNamespace(
            device="cpu",
            tp_rank=0,
            custom_weight_loaders={"my.custom.loader"},
            get_model=lambda: strict_model,
            get_model_runner=lambda: fake_runner,
        )

        def _fake_custom_loader(model, named_tensors):
            model.load_weights(named_tensors)

        with (
            patch(
                "sglang.srt.model_executor.model_runner_components.weight_updater.assert_weight_cache_inactive"
            ),
            patch(
                "sglang.srt.model_executor.model_runner_components.weight_updater._unsupported_derived_weight_cache_error",
                return_value=None,
            ),
            patch(
                "sglang.srt.model_executor.model_runner_components.weight_updater.monkey_patch_torch_reductions"
            ),
            patch(
                "sglang.srt.model_executor.model_runner_components.weight_updater.get_parallel",
                return_value=SimpleNamespace(tp_size=1, pp_size=1),
            ),
            patch(
                "sglang.srt.model_executor.model_runner_components.weight_updater._engine_rank",
                return_value=0,
            ),
            patch(
                "sglang.srt.model_executor.model_runner_components.weight_updater.dynamic_import",
                return_value=_fake_custom_loader,
            ),
            patch.object(
                torch,
                "get_device_module",
                return_value=SimpleNamespace(current_device=lambda: 0),
            ),
        ):
            ok, msg = WeightUpdater.update_weights_from_tensor.__wrapped__(
                updater,
                [("weight_a", torch.ones(2))],
                load_format="my.custom.loader",
            )
        self.assertTrue(ok, msg)

        # update_weights_from_ipc must also allow partial bucket updates.
        class _FakeWorker:
            def __init__(self, runner):
                self.runner = runner

            def update_weights_from_ipc(self, handles):
                self.runner.model.load_weights([("weight_a", torch.ones(2))])

        fake_mod = SimpleNamespace(
            SGLangCheckpointEngineWorkerExtensionImpl=_FakeWorker
        )
        with (
            patch.dict(
                "sys.modules",
                {"sglang.srt.checkpoint_engine.checkpoint_engine_worker": fake_mod},
            ),
            patch(
                "sglang.srt.model_executor.model_runner_components.weight_updater.assert_weight_cache_inactive"
            ),
            patch(
                "sglang.srt.model_executor.model_runner_components.weight_updater._unsupported_derived_weight_cache_error",
                return_value=None,
            ),
        ):
            ok, msg = WeightUpdater.update_weights_from_ipc.__wrapped__(
                updater, SimpleNamespace(zmq_handles={"GPU-0": "ipc://test"})
            )
        self.assertTrue(ok, msg)

    def test_nemotron_shortcut_unloaded_params_follows_strict_env(self):
        from sglang.srt.environ import envs
        from sglang.srt.models.nemotron_shortcut import warn_unloaded_params

        model = torch.nn.Module()
        model.weight_a = torch.nn.Parameter(torch.zeros(2), requires_grad=False)
        model.weight_b = torch.nn.Parameter(torch.zeros(2), requires_grad=False)
        params_dict = dict(model.named_parameters())

        with self.assertRaisesRegex(RuntimeError, "weight_b"):
            warn_unloaded_params(params_dict, {"weight_a"}, model=model)

        with envs.SGLANG_DISABLE_STRICT_WEIGHT_LOAD.override(True):
            with self.assertLogs(
                "sglang.srt.models.nemotron_shortcut", level="WARNING"
            ) as logs:
                warn_unloaded_params(params_dict, {"weight_a"}, model=model)
        self.assertTrue(any("weight_b" in line for line in logs.output), logs.output)


if __name__ == "__main__":
    unittest.main()
