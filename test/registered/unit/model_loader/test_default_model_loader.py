import json
import os
import tempfile
import unittest
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import safetensors
import torch
from safetensors.torch import save_file

import sglang.srt.model_loader.loader as loader_mod
import sglang.srt.model_loader.weight_utils as weight_utils
from sglang.srt.configs.load_config import LoadConfig, LoadFormat
from sglang.srt.model_loader.loader import (
    DefaultModelLoader,
    QuantizedRLModelLoader,
    RunaiModelStreamerLoader,
)
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")

_SAFETENSORS_ITERATORS = (
    (weight_utils.safetensors_weights_iterator, {}),
    (
        weight_utils.buffered_multi_thread_safetensors_weights_iterator,
        {"max_workers": 2},
    ),
)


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
            get_context().override_server_args(),
            patch.object(loader_mod, "_checkpoint_files", {}),
        ):
            save_file(checkpoint, os.path.join(model_path, "model.safetensors"))
            model_config = SimpleNamespace(
                model_path=model_path,
                revision=None,
                hf_config=SimpleNamespace(),
            )
            model = torch.nn.Module()
            external_source = DefaultModelLoader.Source.init_new(
                model_config,
                model,
                skip_weight_names=(name for name in (external_name,)),
            )
            self.assertIsInstance(external_source.skip_weight_names, frozenset)
            for multithread in (False, True):
                with self.subTest(multithread=multithread):
                    loader = DefaultModelLoader(
                        LoadConfig(
                            model_loader_extra_config={
                                "enable_multithread_load": multithread
                            }
                        )
                    )
                    with patch.object(safetensors, "safe_open", guard_safe_open):
                        loaded = dict(loader._get_weights_iterator(external_source))
                    torch.testing.assert_close(loaded, expected)
                    source = DefaultModelLoader.Source.init_new(model_config, model)
                    reloaded = dict(loader._get_weights_iterator(source))
                    torch.testing.assert_close(reloaded, checkpoint)
                    del loaded, reloaded

    def test_external_weights_reject_incompatible_loaders_and_formats(self):
        """Reject unsupported loaders and formats before opening checkpoint files."""
        source = DefaultModelLoader.Source(
            "unused", None, skip_weight_names=frozenset({"w"})
        )
        for load_format, loader_class in (
            (LoadFormat.FASTSAFETENSORS, DefaultModelLoader),
            (LoadFormat.INSTANTTENSOR, DefaultModelLoader),
            (LoadFormat.PT, DefaultModelLoader),
            (LoadFormat.NPCACHE, DefaultModelLoader),
            (LoadFormat.FLASH_RL, QuantizedRLModelLoader),
            (LoadFormat.RUNAI_STREAMER, RunaiModelStreamerLoader),
        ):
            if loader_class is RunaiModelStreamerLoader:
                loader = object.__new__(RunaiModelStreamerLoader)
            else:
                loader = loader_class(LoadConfig(load_format=load_format))
            with (
                self.subTest(load_format=load_format),
                patch.object(loader_mod, "_checkpoint_files", {}) as checkpoint_files,
                patch.object(
                    loader,
                    "_prepare_weights",
                    side_effect=AssertionError(
                        "unsupported loader prepared a checkpoint"
                    ),
                ),
            ):
                with self.assertRaisesRegex(ValueError, "mmap safetensors loader"):
                    loader._get_weights_iterator(source)
                self.assertEqual(checkpoint_files, {})

        loader = DefaultModelLoader(LoadConfig(load_format=LoadFormat.AUTO))
        with (
            self.subTest(load_format=LoadFormat.AUTO, checkpoint_format=".bin"),
            tempfile.TemporaryDirectory() as model_path,
            get_context().override_server_args(),
            patch.object(loader_mod, "_checkpoint_files", {}) as checkpoint_files,
        ):
            open(os.path.join(model_path, "pytorch_model.bin"), "wb").close()
            source = DefaultModelLoader.Source(
                model_path, None, skip_weight_names=source.skip_weight_names
            )
            with self.assertRaisesRegex(ValueError, "mmap safetensors loader"):
                loader._get_weights_iterator(source)
            self.assertEqual(checkpoint_files, {})

    def test_external_weights_require_mmap_without_checkpoint_prefetch(self):
        """Reject unsupported modes before publishing checkpoint paths."""
        source = DefaultModelLoader.Source(
            "secondary", None, skip_weight_names=frozenset({"w"})
        )
        resolved_source = DefaultModelLoader.ResolvedSource(
            source=source,
            hf_folder="secondary",
            weight_files=("secondary.safetensors",),
            use_safetensors=True,
        )
        for multithread in (False, True):
            loader = DefaultModelLoader(
                LoadConfig(
                    load_format=LoadFormat.SAFETENSORS,
                    model_loader_extra_config={"enable_multithread_load": multithread},
                )
            )
            for server_args, iterator_args in (
                ({"weight_loader_disable_mmap": True}, {}),
                ({"weight_loader_prefetch_checkpoints": True}, {}),
                ({}, {"startup_prefetch_started": True}),
                ({}, {"startup_prefetch_active": True}),
            ):
                with (
                    self.subTest(
                        multithread=multithread,
                        server_args=server_args,
                        iterator_args=iterator_args,
                    ),
                    get_context().override_server_args(**server_args),
                    patch.object(
                        loader_mod, "_checkpoint_files", {}
                    ) as checkpoint_files,
                ):
                    with self.assertRaisesRegex(
                        ValueError, "without whole-file prefetch"
                    ):
                        loader._get_weights_iterator(
                            source, resolved_source=resolved_source, **iterator_args
                        )
                    self.assertEqual(checkpoint_files, {})

        # An exclusion on a secondary source also prevents staging the primary.
        loader = DefaultModelLoader(LoadConfig())
        model_config = SimpleNamespace(model_path="primary", revision=None)
        model = torch.nn.Module()
        model.secondary_weights = (source,)
        with (
            self.subTest(phase="resolve_model_weights"),
            patch.object(loader_mod, "_checkpoint_files", {}) as checkpoint_files,
            patch.object(
                loader,
                "_prepare_weights",
                side_effect=AssertionError("startup prefetch prepared a checkpoint"),
            ),
        ):
            with self.assertRaisesRegex(ValueError, "whole-file prefetch"):
                loader.resolve_model_weights(model_config, model)
            self.assertEqual(checkpoint_files, {})

        with (
            self.subTest(phase="start_checkpoint_prefetch"),
            patch.object(
                loader_mod,
                "_prefetch_all_checkpoints",
                side_effect=AssertionError("startup prefetch opened a checkpoint"),
            ),
            self.assertRaisesRegex(ValueError, "whole-file prefetch"),
        ):
            loader.start_checkpoint_prefetch((resolved_source,), num_threads=1)

        for iterator, options in _SAFETENSORS_ITERATORS:
            for flag in ("disable_mmap", "prefetch"):
                with (
                    self.subTest(iterator=iterator.__name__, flag=flag),
                    self.assertRaisesRegex(ValueError, "without whole-file prefetch"),
                ):
                    list(
                        iterator(
                            [], skip_weight_names=("w",), **options, **{flag: True}
                        )
                    )

    def test_skip_weight_names_reject_invalid_values(self):
        """Invalid exclusions must fail instead of changing how names are matched."""
        for invalid in (
            "external.weight",
            "",
            b"external.weight",
            bytearray(b""),
            memoryview(b""),
            None,
            ("w", 1),
            frozenset({1}),
        ):
            with (
                self.subTest(consumer="Source", skip_weight_names=invalid),
                self.assertRaises(TypeError),
            ):
                DefaultModelLoader.Source("unused", None, skip_weight_names=invalid)
            for iterator, options in _SAFETENSORS_ITERATORS:
                with (
                    self.subTest(consumer=iterator.__name__, skip_weight_names=invalid),
                    self.assertRaises(TypeError),
                ):
                    list(iterator([], skip_weight_names=invalid, **options))

    def test_skipped_shards_keep_their_page_cache(self):
        """Drop page cache only for materialized shards when exclusions are active."""
        external_name = "external.weight"
        local = {"local.weight": torch.ones(1)}
        external = {external_name: torch.ones(2)}
        with tempfile.TemporaryDirectory() as model_path:
            external_file = os.path.join(model_path, "external.safetensors")
            mixed_file = os.path.join(model_path, "mixed.safetensors")
            empty_file = os.path.join(model_path, "empty.safetensors")
            save_file(external, external_file)
            save_file({**external, **local}, mixed_file)
            save_file({}, empty_file)
            for iterator, options in _SAFETENSORS_ITERATORS:
                dropped = []
                with (
                    self.subTest(iterator=iterator.__name__),
                    patch.object(
                        weight_utils,
                        "_drop_file_cache_after_load",
                        side_effect=dropped.append,
                    ),
                ):
                    loaded = dict(
                        iterator(
                            [external_file, mixed_file],
                            drop_cache_after_load=True,
                            skip_weight_names=(external_name,),
                            **options,
                        )
                    )
                    torch.testing.assert_close(loaded, local)
                    self.assertEqual(dropped, [mixed_file])
                    del loaded

                    self.assertEqual(
                        list(
                            iterator(
                                [empty_file], drop_cache_after_load=True, **options
                            )
                        ),
                        [],
                    )
                    self.assertEqual(dropped, [mixed_file, empty_file])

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
            with (
                self.subTest(loader=loader_class.__name__),
                tempfile.TemporaryDirectory() as model_path,
            ):
                events = []
                loader = loader_class(LoadConfig(load_format=LoadFormat.SAFETENSORS))
                model = Mock(quant_config=None)
                model.eval.return_value = model
                model.load_weights.side_effect = lambda weights: events.append(
                    ("load", [(name, tensor.item()) for name, tensor in weights])
                )
                module = Mock()
                module.quant_method.process_weights_after_loading.side_effect = (
                    lambda _: events.append("postprocess")
                )
                model.named_modules.return_value = [("layer", module)]
                model_config = SimpleNamespace(modelopt_quant=None, dtype=torch.float32)
                checkpoint = os.path.join(model_path, "model.safetensors")
                save_file({"deferred": torch.tensor(2)}, checkpoint)
                resolved_source = DefaultModelLoader.ResolvedSource(
                    source=DefaultModelLoader.Source(model_path, None),
                    hf_folder=model_path,
                    weight_files=(checkpoint,),
                    use_safetensors=True,
                )

                with (
                    get_context().override_server_args(
                        weight_loader_prefetch_checkpoints=True
                    ),
                    patch.object(loader_mod, "_checkpoint_files", {}),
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
                        loader,
                        "_get_all_weights",
                        return_value=iter([("direct", torch.tensor(1))]),
                    ),
                    patch.object(
                        loader,
                        "_prepare_weights",
                        side_effect=AssertionError(
                            "deferred load resolved weights again"
                        ),
                    ),
                    patch.object(
                        weight_utils,
                        "_prefetch_all_checkpoints",
                        side_effect=AssertionError("deferred load restarted prefetch"),
                    ),
                    patch.object(
                        loader_mod,
                        "buffered_multi_thread_safetensors_weights_iterator",
                        side_effect=AssertionError(
                            "deferred load competed with prefetch"
                        ),
                    ),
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


if __name__ == "__main__":
    unittest.main()
