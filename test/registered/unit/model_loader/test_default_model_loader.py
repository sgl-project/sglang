import json
import os
import tempfile
import unittest
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import safetensors
import torch
from safetensors.torch import save_file

import sglang.srt.model_loader.loader as loader_mod
from sglang.srt.configs.load_config import LoadConfig, LoadFormat
from sglang.srt.model_loader.loader import DefaultModelLoader, RunaiModelStreamerLoader
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


class TestDefaultModelLoader(CustomTestCase):
    def test_external_weights_are_skipped_before_tensor_access(self):
        """Mixed shards must load local tensors without accessing external rows."""
        table = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
        external_name = f"{table}.shard_0.weight"
        expected = {
            f"{table}.weight_scale": torch.tensor([0.5]),
            "model.layers.1.attn.q_proj.weight": torch.tensor([[1.0, 2.0]]),
        }
        checkpoint = {external_name: torch.ones(2, 3), **expected}
        runtime = SimpleNamespace(
            weight_loader_disable_mmap=False,
            weight_loader_prefetch_checkpoints=False,
            weight_loader_prefetch_num_threads=1,
            weight_loader_drop_cache_after_load=False,
        )
        safe_open = safetensors.safe_open

        @contextmanager
        def guard_safe_open(*args, **kwargs):
            with safe_open(*args, **kwargs) as reader:

                def get_tensor(name):
                    self.assertNotEqual(name, external_name)
                    return reader.get_tensor(name)

                yield SimpleNamespace(keys=reader.keys, get_tensor=get_tensor)

        with (
            tempfile.TemporaryDirectory() as model_path,
            patch.object(loader_mod, "get_server_args", return_value=None),
            patch.object(loader_mod, "get_model", return_value=runtime),
            patch.object(loader_mod, "_checkpoint_files", {}),
        ):
            save_file(checkpoint, os.path.join(model_path, "model.safetensors"))
            model_config = SimpleNamespace(
                model_path=model_path,
                revision=None,
                hf_config=SimpleNamespace(),
            )
            source = DefaultModelLoader.Source.init_new(model_config, SimpleNamespace())
            external_source = replace(
                source, skip_weight_names=frozenset({external_name})
            )
            for extra_config in ({}, {"enable_multithread_load": False}):
                with self.subTest(loader_extra_config=extra_config):
                    loader = DefaultModelLoader(
                        LoadConfig(model_loader_extra_config=extra_config)
                    )
                    with patch.object(safetensors, "safe_open", guard_safe_open):
                        loaded = dict(loader._get_weights_iterator(external_source))
                    self.assertEqual(loaded.keys(), expected.keys())
                    for name, tensor in expected.items():
                        torch.testing.assert_close(loaded[name], tensor)
                    # A subsequent load uses its own explicit set of skipped keys.
                    reloaded = dict(loader._get_weights_iterator(source))
                    torch.testing.assert_close(
                        reloaded[external_name], checkpoint[external_name]
                    )
                    del loaded, reloaded

    def test_external_weights_require_mmap_without_checkpoint_prefetch(self):
        source = DefaultModelLoader.Source(
            model_or_path="model",
            revision=None,
            skip_weight_names=frozenset({"external.weight"}),
        )
        resolved_source = DefaultModelLoader.ResolvedSource(
            source=source, hf_folder="model", weight_files=(), use_safetensors=True
        )
        for load_format, disable_mmap, prefetch in (
            (LoadFormat.FASTSAFETENSORS, False, False),
            (LoadFormat.SAFETENSORS, True, False),
            (LoadFormat.SAFETENSORS, False, True),
        ):
            runtime = SimpleNamespace(
                weight_loader_disable_mmap=disable_mmap,
                weight_loader_prefetch_checkpoints=prefetch,
                weight_loader_prefetch_num_threads=1,
                weight_loader_drop_cache_after_load=False,
            )
            with (
                self.subTest(
                    load_format=load_format, mmap=not disable_mmap, prefetch=prefetch
                ),
                patch.object(loader_mod, "get_model", return_value=runtime),
                patch.object(loader_mod, "_checkpoint_files", {}),
                self.assertRaisesRegex(ValueError, r"mmap|prefetch|safetensors"),
            ):
                loader = DefaultModelLoader(LoadConfig(load_format=load_format))
                list(
                    loader._get_weights_iterator(
                        source, resolved_source=resolved_source
                    )
                )

        with self.assertRaisesRegex(ValueError, "prefetch"):
            DefaultModelLoader.start_checkpoint_prefetch(
                (resolved_source,), num_threads=1
            )

    def test_external_weights_reject_runai_streaming_before_checkpoint_access(self):
        loader = object.__new__(RunaiModelStreamerLoader)
        source = loader.Source(
            model_or_path="unused",
            revision=None,
            skip_weight_names=frozenset({"external.weight"}),
        )
        with (
            patch.object(
                loader,
                "_prepare_weights",
                side_effect=AssertionError("streaming opened the checkpoint"),
            ),
            self.assertRaisesRegex(ValueError, "mmap safetensors loader"),
        ):
            list(loader._get_weights_iterator(source))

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


if __name__ == "__main__":
    unittest.main()
