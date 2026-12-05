import json
import os
import tempfile
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

import sglang.srt.model_loader.loader as loader_mod
import sglang.srt.model_loader.weight_utils as weight_utils
from sglang.srt.configs.load_config import LoadConfig, LoadFormat
from sglang.srt.model_loader.loader import DefaultModelLoader
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


class TestDefaultModelLoader(CustomTestCase):
    def test_fastsafetensors_reload_stays_inside_its_pipeline_stage(self):
        """Sequential PP reloads cannot join WORLD before later stages have
        received the request. Both iterator selection and the native loader
        must honor the supplied stage group."""

        class Group:
            def __init__(self, size, blocked=False):
                self.width = size
                self.blocked = blocked

            def rank(self):
                return 0

            def size(self):
                if self.blocked:
                    raise RuntimeError("Other DP shard is still in MLP sync")
                return self.width

        class World:
            def size(self):
                raise RuntimeError("Later PP stages have not entered WORLD loading")

            rank = size

        files = [f"w{i}" for i in range(4)]
        expected = {name: torch.tensor([i]) for i, name in enumerate(files)}

        class FileLoader:
            def __init__(self, group, device, nogds):
                self.files = []

            def add_filenames(self, by_rank):
                self.files = [name for names in by_rank.values() for name in names]

            def copy_files_to_device(self):
                return SimpleNamespace(
                    key_to_rank_lidx=dict.fromkeys(self.files),
                    get_tensor=lambda name: expected[name],
                )

            def close(self):
                pass

        for width, dp, cp, pp, local in (
            (1, 1, 1, 2, False),
            (2, 1, 1, 2, False),
            (4, 2, 1, 2, True),
            (4, 2, 1, 1, True),
            (8, 2, 2, 2, True),
            (4, 2, 2, 2, True),
            (4, 2, 1, 2, False),
        ):
            stage = Group(width, blocked=local and dp > 1)
            shard_tp = width // (dp * cp)
            with (
                self.subTest(stage_tp=width, dp=dp, cp=cp, pp=pp, local=local),
                get_parallel().override(
                    pp_size=pp,
                    tp_size=width,
                    num_dp_ranks=dp,
                    attn_dp_enabled=dp > 1,
                    enable_dp_attention_local_control_broadcast=local,
                    attn_tp_group=SimpleNamespace(
                        world_size=shard_tp, device_group=Group(shard_tp)
                    ),
                    attn_cp_group=SimpleNamespace(
                        world_size=cp, device_group=Group(cp)
                    ),
                    tp_group=SimpleNamespace(world_size=width, device_group=stage),
                ),
                get_context().override_server_args(
                    weight_loader_disable_mmap=False,
                    weight_loader_prefetch_checkpoints=False,
                    weight_loader_drop_cache_after_load=False,
                ),
                patch.object(weight_utils, "SafeTensorsFileLoader", FileLoader),
                patch.object(weight_utils, "SingleGroup", return_value=Group(1)),
                patch("torch.distributed.is_initialized", return_value=True),
                patch("torch.distributed.group", SimpleNamespace(WORLD=World())),
                patch("torch.cuda.current_device", return_value=0),
            ):
                loader = DefaultModelLoader(
                    LoadConfig(
                        load_format="fastsafetensors",
                        load_group=weight_utils.get_pp_stage_load_group(),
                    )
                )
                source = DefaultModelLoader.Source("checkpoint", None)
                resolved = DefaultModelLoader.ResolvedSource(
                    source, ".", tuple(files), True
                )
                loaded = dict(
                    loader._get_weights_iterator(source, resolved_source=resolved)
                )
                self.assertEqual(loaded.keys(), expected.keys())
                for name in expected:
                    torch.testing.assert_close(loaded[name], expected[name])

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
