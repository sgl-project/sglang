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
from safetensors.torch import save_file
from torch import nn

import sglang.srt.model_loader.loader as loader_mod
from sglang.srt.beam_search.trie_config import TRIE_OUTPUT_HEAD_FILENAME
from sglang.srt.configs.load_config import LoadConfig, LoadFormat
from sglang.srt.model_loader.loader import (
    DefaultModelLoader,
    LayeredModelLoader,
    ModelOptModelLoader,
    PreshardedModelLoader,
)
from sglang.srt.model_loader.weight_layout import ModelLayout
from sglang.srt.runtime_context import override_platform
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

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

    def _assert_only_draft_weight_loaded(self):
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

    def test_ordinary_load_does_not_read_unused_shards(self):
        self._assert_only_draft_weight_loaded()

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
                self._assert_only_draft_weight_loaded()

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
    def test_auto_excludes_sid_trie_before_selecting_checkpoint_format(self):
        loader = DefaultModelLoader(LoadConfig(load_format=LoadFormat.AUTO))
        weights = {"model.weight": torch.ones(1)}
        for filename in ("pytorch_model.bin", "model.safetensors"):
            with (
                self.subTest(filename=filename),
                tempfile.TemporaryDirectory() as folder,
            ):
                safetensors.torch.save_file(
                    {"root_token_ids": torch.tensor([0])},
                    os.path.join(folder, TRIE_OUTPUT_HEAD_FILENAME),
                )
                checkpoint = os.path.join(folder, filename)
                use_safetensors = filename.endswith(".safetensors")
                if use_safetensors:
                    safetensors.torch.save_file(weights, checkpoint)
                else:
                    torch.save(weights, checkpoint)

                _, weight_files, selected_safetensors = loader._prepare_weights(
                    model_name_or_path=folder,
                    revision=None,
                    fall_back_to_pt=False,
                    verify_checksum=False,
                )

                self.assertEqual(weight_files, [checkpoint])
                self.assertEqual(selected_safetensors, use_safetensors)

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

    def test_prepare_weights_raises_on_glob_vs_isfile_mismatch(self):
        """DefaultModelLoader._prepare_weights must fail if glob omits a shard that passes os.path.isfile."""
        with tempfile.TemporaryDirectory() as model_path:
            shard1 = os.path.join(model_path, "model-00001-of-00002.safetensors")
            shard2 = os.path.join(model_path, "model-00002-of-00002.safetensors")
            for path in (shard1, shard2):
                open(path, "w").close()
            with open(
                os.path.join(model_path, "model.safetensors.index.json"), "w"
            ) as f:
                json.dump(
                    {
                        "weight_map": {
                            "w1": os.path.basename(shard1),
                            "w2": os.path.basename(shard2),
                        }
                    },
                    f,
                )

            loader = DefaultModelLoader(LoadConfig(load_format=LoadFormat.AUTO))
            with (
                patch.object(loader_mod, "get_server_args", return_value=None),
                patch.object(loader_mod.glob, "glob", return_value=[shard1]),
                self.assertRaisesRegex(
                    RuntimeError,
                    r"directory listing.*model-00002-of-00002\.safetensors",
                ),
            ):
                loader._prepare_weights(model_path, None, fall_back_to_pt=False)

    def test_boot_paths_preserve_load_order_and_custom_override(self):
        class CustomModelLoader(DefaultModelLoader):
            def load_weights_and_postprocess(self, model, weights, target_device):
                events.append("override")
                DefaultModelLoader.load_weights_and_postprocess(
                    model, weights, target_device
                )

        for loader_class, enabled, split in (
            (DefaultModelLoader, False, False),
            (DefaultModelLoader, True, False),
            (DefaultModelLoader, True, True),
            (CustomModelLoader, True, False),
        ):
            with self.subTest(loader_class.__name__, layouts=enabled, split=split):
                events = []
                by_layout = enabled and loader_class is DefaultModelLoader

                class Plan:
                    reads = ()

                    def load(self, weights):
                        events.append("plan")

                    def __del__(self):
                        events.append("release")

                loader = loader_class(LoadConfig())
                model = Mock(quant_config=None)
                vision_cache = SimpleNamespace(
                    clear_geometry_cache=lambda: events.append("clear_cache")
                )
                model.modules.return_value = (vision_cache,)
                model.eval.return_value = model
                model.load_weights.side_effect = lambda weights: events.append(
                    ("load", list(weights))
                )
                model.post_load_weights = lambda: events.append("hook")
                if split:
                    model.transform_weights = lambda: events.append("transform")
                    model.bind_runtime = lambda: events.append("bind")
                else:
                    del model.transform_weights
                module = Mock()
                module.quant_method.process_weights_after_loading.side_effect = (
                    lambda _: events.append("postprocess")
                )
                model.named_modules.return_value = [("layer", module)]
                model_config = SimpleNamespace(
                    modelopt_quant=None, dtype=torch.float32, hf_config=None
                )
                resolved_source = SimpleNamespace(source=object())

                with (
                    loader_mod.envs.SGLANG_ENABLE_DECLARATIVE_WEIGHT_LOADER.override(
                        enabled
                    ),
                    patch.object(
                        loader_mod,
                        "get_weight_layout",
                        return_value=ModelLayout(),
                    ),
                    patch.object(loader_mod, "LoadPlan", lambda **_: Plan()),
                    # A log handler that keeps its records must not keep the plan.
                    self.assertLogs(loader_mod.logger) if by_layout else nullcontext(),
                    patch.object(loader, "resolve_model_weights", return_value=()),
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
                # A layout replaces only the serial load of the default loader. Its plan
                # refers to every parameter, so packing must not run beside it.
                if by_layout and split:
                    expected[:2] = [
                        "plan",
                        "transform",
                        "clear_cache",
                        "release",
                        "postprocess",
                        "bind",
                    ]
                elif by_layout:
                    expected[:2] = [
                        "plan",
                        "hook",
                        "clear_cache",
                        "release",
                        "postprocess",
                    ]
                self.assertEqual(events, expected)
                get_weights.assert_called_once_with(
                    resolved_source.source,
                    resolved_source=resolved_source,
                    startup_prefetch_started=True,
                    startup_prefetch_active=True,
                )

    def test_what_keeps_its_own_way_to_load(self):
        class CustomModelLoader(DefaultModelLoader):
            """It can load in another way."""

        def may_use_layouts(
            *,
            on=True,
            loader_class=DefaultModelLoader,
            ascend=False,
            sail=False,
            hf_config=None,
            **load_config,
        ):
            with (
                loader_mod.envs.SGLANG_ENABLE_DECLARATIVE_WEIGHT_LOADER.override(on),
                patch.object(loader_mod, "_is_npu", ascend),
                override_platform(is_sail=sail),
            ):
                return loader_class(LoadConfig(**load_config))._may_use_layouts(
                    SimpleNamespace(hf_config=hf_config)
                )

        self.assertTrue(may_use_layouts())
        self.assertTrue(may_use_layouts(load_format=LoadFormat.SAFETENSORS))
        for changed in (
            dict(on=False),
            dict(loader_class=CustomModelLoader),
            # It frees the tensors of one file when it goes on to the next.
            dict(load_format=LoadFormat.FASTSAFETENSORS),
            # These builds have parameters that no layout describes yet.
            dict(ascend=True),
            dict(sail=True),
            # The reader gives these weights other names or values than the headers.
            dict(draft_model_idx=1),
            dict(hf_config=SimpleNamespace(ora_precision="fp8")),
        ):
            with self.subTest(changed):
                self.assertFalse(may_use_layouts(**changed))

    @staticmethod
    def _load_small(build, files, *, layout, cut=()):
        """A model that ``build`` makes, loaded from files of these tensors. Those in
        ``cut`` have a header and nothing after it."""
        with (
            tempfile.TemporaryDirectory() as path,
            published_topology(),
            loader_mod.envs.SGLANG_ENABLE_DECLARATIVE_WEIGHT_LOADER.override(layout),
            patch.object(loader_mod, "_initialize_model", lambda *_: build()),
            patch.object(loader_mod, "_get_quantization_config", return_value=None),
        ):
            for name, tensors in files.items():
                file = os.path.join(path, f"{name}.safetensors")
                save_file(tensors, file)
                if name in cut:
                    data = sum(tensor.nbytes for tensor in tensors.values())
                    os.truncate(file, os.path.getsize(file) - data)
            return DefaultModelLoader(LoadConfig()).load_model(
                model_config=SimpleNamespace(
                    model_path=path,
                    revision=None,
                    dtype=torch.float32,
                    hf_config=SimpleNamespace(),
                ),
                device_config=SimpleNamespace(device="cpu"),
            )

    def test_a_layout_sees_the_names_that_load_weights_sees(self):
        """MXFP8 files spell a scale differently. A tensor in two files is refused."""

        class Model(nn.Module):
            weight_layout = ModelLayout()

            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace()
                self.quant_config = SimpleNamespace(get_name=lambda: "mxfp8")
                self.proj = nn.Linear(4, 2, bias=False)
                self.proj.weight_scale_inv = nn.Parameter(torch.zeros(2, 1))

            def load_weights(self, weights):
                for name, tensor in weights:
                    self.get_parameter(name).data.copy_(tensor)

        tensors = {
            "proj.weight": torch.arange(8.0).reshape(2, 4),
            "proj.weight_scale": torch.tensor([[3.0], [5.0]]),
        }
        for layout in (False, True):
            model = self._load_small(Model, {"a": tensors}, layout=layout)
            torch.testing.assert_close(
                model.proj.weight_scale_inv, tensors["proj.weight_scale"]
            )
        files = {"a": tensors, "b": {"proj.weight": torch.zeros(2, 4)}}
        with self.assertRaisesRegex(ValueError, "proj.weight is in .*a.* and .*b"):
            self._load_small(Model, files, layout=True)
        # Prefixed MXFP8 sources rename weight_scale after applying the prefix,
        # and a corrupt shard header is rejected rather than silently skipped.
        with tempfile.TemporaryDirectory() as path:
            prefixed = os.path.join(path, "prefixed.safetensors")
            save_file(
                {
                    "weight": tensors["proj.weight"],
                    "weight_scale": tensors["proj.weight_scale"],
                },
                prefixed,
            )
            source = DefaultModelLoader.ResolvedSource(
                source=DefaultModelLoader.Source(path, None, prefix="proj."),
                hf_folder=path,
                weight_files=(prefixed,),
                use_safetensors=True,
            )
            headers, _ = loader_mod._read_headers(model=Model(), sources=(source,))
            self.assertIn("proj.weight_scale_inv", headers)
            bad = os.path.join(path, "bad.safetensors")
            with open(bad, "wb"):
                pass
            bad_source = DefaultModelLoader.ResolvedSource(
                source=DefaultModelLoader.Source(path, None),
                hf_folder=path,
                weight_files=(bad,),
                use_safetensors=True,
            )
            with self.assertRaisesRegex(ValueError, "Invalid safetensors header"):
                loader_mod._read_headers(model=Model(), sources=(bad_source,))

    def test_only_the_header_of_a_file_without_needed_tensors_is_read(self):
        class Model(nn.Module):
            weight_layout = ModelLayout(ignore=["draft.*"])

            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace()
                self.quant_config = None
                self.proj = nn.Linear(4, 2, bias=False)

        value = torch.arange(8.0).reshape(2, 4)
        files = {"a": {"proj.weight": value}, "b": {"draft.proj.weight": value}}
        model = self._load_small(Model, files, layout=True, cut=("b",))
        torch.testing.assert_close(model.proj.weight, value)

    def test_a_model_picks_its_layout_from_the_checkpoint(self):
        """The function sees every name of the files. Returning None loads as before."""

        def pick(config, names):
            if "old.weight" in names:
                return None
            source = "packed" if "packed.weight" in names else config.source
            return ModelLayout(weights={"proj": source})

        class Model(nn.Module):
            weight_layout = pick

            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(source="plain")
                self.quant_config = None
                self.proj = nn.Linear(4, 2, bias=False)

            def load_weights(self, weights):
                self.proj.weight.data.copy_(dict(weights)["old.weight"] * 10)

        value = torch.arange(8.0).reshape(2, 4)
        for name, scale in (("packed", 1), ("plain", 1), ("old", 10)):
            with self.subTest(name):
                files = {"a": {f"{name}.weight": value}}
                model = self._load_small(Model, files, layout=True)
                torch.testing.assert_close(model.proj.weight, value * scale)
        with self.assertRaisesRegex(ValueError, "has no plain.weight"):
            self._load_small(Model, {"a": {"other.weight": value}}, layout=True)


def _shard_loaders():
    return (
        (LoadFormat.SHARDED_STATE, loader_mod.ShardedStateLoader),
        (LoadFormat.PRESHARDED, loader_mod.PreshardedModelLoader),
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
            for load_format, expected_loader in _shard_loaders():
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
                _shard_loaders(),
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
            for load_format, expected in _shard_loaders():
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
                for load_format, shard_loader in _shard_loaders():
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
                    quantization=quantization,
                    hf_config=SimpleNamespace(architectures=["LlamaForCausalLM"]),
                    _is_already_quantized=lambda: True,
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

    def test_reload_uses_original_projection_sizes(self):
        from safetensors.torch import save_file

        from sglang.srt.runtime_context import get_parallel

        model = self._model(is_gated=True, intermediate=232)
        state = {k: v.clone() for k, v in model.state_dict().items()}
        loaded = self._load(model, state)
        key = "experts.w13_weight"
        expected = loaded.state_dict()[key].float()
        loaded.state_dict()[key].zero_()
        loader = loader_mod.ShardedStateLoader(LoadConfig(load_format="sharded_state"))
        with (
            tempfile.TemporaryDirectory() as directory,
            get_parallel().override(tp_rank=0, tp_size=1, pp_rank=0),
        ):
            path = os.path.join(directory, "model-rank-0-part-0.safetensors")
            config = SimpleNamespace(
                model_path=directory, revision=None, is_lm_only=True
            )
            state["vision_tower.proj"] = torch.ones(4)
            save_file(state, path)
            loader.reload_weights(loaded, config)
            torch.testing.assert_close(
                loaded.state_dict()[key].float(), expected, rtol=0, atol=0
            )
            state[key] = state[key][:, :-2].contiguous()
            save_file(state, path)
            with self.assertRaisesRegex(ValueError, "Unexpected processed shard shape"):
                loader.reload_weights(loaded, config)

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


class TestOverrideLoadFormatExtraConfigFiltering(CustomTestCase):
    def test_draft_auto_drops_enable_gds_from_fastsafetensors_target(self):
        from sglang.srt.model_executor.model_runner_components import (
            load_model_utils,
        )

        fake_model = SimpleNamespace(
            load_format="fastsafetensors",
            download_dir=None,
            model_loader_extra_config='{"enable_gds": false, "num_threads": 4}',
            remote_instance_weight_loader_backend=None,
            modelopt_quant=None,
            modelopt_checkpoint_restore_path=None,
            modelopt_checkpoint_save_path=None,
            modelopt_export_path=None,
            quantize_and_serve=False,
        )
        with patch.object(load_model_utils, "get_model", return_value=fake_model):
            draft_cfg = load_model_utils.build_model_selection_load_config("auto")
            target_cfg = load_model_utils.build_model_selection_load_config(None)

        self.assertEqual(draft_cfg.load_format, "auto")
        self.assertEqual(draft_cfg.model_loader_extra_config, {"num_threads": 4})
        # Draft config passes DefaultModelLoader validation cleanly.
        DefaultModelLoader(draft_cfg)
        self.assertEqual(target_cfg.load_format, "fastsafetensors")
        self.assertEqual(
            target_cfg.model_loader_extra_config,
            {"enable_gds": False, "num_threads": 4},
        )
        DefaultModelLoader(target_cfg)

    def test_draft_fastsafetensors_drops_max_inflight_bytes_from_auto_target(self):
        from sglang.srt.model_executor.model_runner_components import (
            load_model_utils,
        )

        fake_model = SimpleNamespace(
            load_format="auto",
            download_dir=None,
            model_loader_extra_config={"max_inflight_bytes": 1024, "num_threads": 2},
            remote_instance_weight_loader_backend=None,
            modelopt_quant=None,
            modelopt_checkpoint_restore_path=None,
            modelopt_checkpoint_save_path=None,
            modelopt_export_path=None,
            quantize_and_serve=False,
        )
        with patch.object(load_model_utils, "get_model", return_value=fake_model):
            draft_cfg = load_model_utils.build_model_selection_load_config(
                "fastsafetensors"
            )
        self.assertEqual(draft_cfg.model_loader_extra_config, {"num_threads": 2})
        DefaultModelLoader(draft_cfg)

    def test_draft_presharded_and_layered_keep_max_inflight_bytes_from_auto_target(
        self,
    ):
        from sglang.srt.model_executor.model_runner_components import (
            load_model_utils,
        )

        fake_model = SimpleNamespace(
            load_format="auto",
            download_dir=None,
            model_loader_extra_config={"max_inflight_bytes": 1024, "num_threads": 2},
            remote_instance_weight_loader_backend=None,
            modelopt_quant=None,
            modelopt_checkpoint_restore_path=None,
            modelopt_checkpoint_save_path=None,
            modelopt_export_path=None,
            quantize_and_serve=False,
        )
        with patch.object(load_model_utils, "get_model", return_value=fake_model):
            presharded_cfg = load_model_utils.build_model_selection_load_config(
                "presharded"
            )
            layered_cfg = load_model_utils.build_model_selection_load_config("layered")

        expected = {"max_inflight_bytes": 1024, "num_threads": 2}
        self.assertEqual(presharded_cfg.model_loader_extra_config, expected)
        self.assertEqual(layered_cfg.model_loader_extra_config, expected)
        PreshardedModelLoader(presharded_cfg)
        LayeredModelLoader(layered_cfg)

    def test_unknown_keys_still_rejected_on_draft_and_target(self):
        from sglang.srt.model_executor.model_runner_components import (
            load_model_utils,
        )

        fake_model = SimpleNamespace(
            load_format="fastsafetensors",
            download_dir=None,
            model_loader_extra_config='{"enable_gds": false, "bogus_key": 1}',
            remote_instance_weight_loader_backend=None,
            modelopt_quant=None,
            modelopt_checkpoint_restore_path=None,
            modelopt_checkpoint_save_path=None,
            modelopt_export_path=None,
            quantize_and_serve=False,
        )
        with patch.object(load_model_utils, "get_model", return_value=fake_model):
            draft_cfg = load_model_utils.build_model_selection_load_config("auto")
        self.assertEqual(draft_cfg.model_loader_extra_config, {"bogus_key": 1})
        with self.assertRaisesRegex(ValueError, "Unexpected extra config keys"):
            DefaultModelLoader(draft_cfg)

    def test_same_format_keeps_strict_validation_for_mismatched_key(self):
        from sglang.srt.model_executor.model_runner_components import (
            load_model_utils,
        )

        fake_model = SimpleNamespace(
            load_format="auto",
            download_dir=None,
            model_loader_extra_config='{"enable_gds": false}',
            remote_instance_weight_loader_backend=None,
            modelopt_quant=None,
            modelopt_checkpoint_restore_path=None,
            modelopt_checkpoint_save_path=None,
            modelopt_export_path=None,
            quantize_and_serve=False,
        )
        with patch.object(load_model_utils, "get_model", return_value=fake_model):
            target_cfg = load_model_utils.build_model_selection_load_config(None)
        with self.assertRaisesRegex(ValueError, "Unexpected extra config keys"):
            DefaultModelLoader(target_cfg)


if __name__ == "__main__":
    unittest.main()
