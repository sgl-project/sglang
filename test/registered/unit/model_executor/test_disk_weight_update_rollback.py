import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file
from torch import nn

from sglang.srt.model_executor.model_runner_components import weight_updater
from sglang.srt.model_loader.loader import DefaultModelLoader
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=30, suite="base-a-test-cpu")


class _RequiredHeadModel(nn.Module):
    required_checkpoint_weights = frozenset({"score.weight", "score.bias"})

    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(16, 8)
        self.score = nn.Linear(8, 3)

    def required_checkpoint_weight_shapes(self):
        return {
            "score.weight": tuple(self.score.weight.shape),
            "score.bias": tuple(self.score.bias.shape),
        }

    def load_weights_partial(self, weights):
        params = dict(self.named_parameters())
        loaded = set()
        for name, weight in weights:
            params[name].data.copy_(weight)
            loaded.add(name)
        return loaded

    def load_weights(self, weights):
        loaded = self.load_weights_partial(weights)
        missing = sorted(self.required_checkpoint_weights - loaded)
        if missing:
            raise ValueError(f"Missing required weights: {missing}")
        return loaded


def _without(state, name):
    return {key: value for key, value in state.items() if key != name}


class TestDiskWeightUpdateRollback(CustomTestCase):
    def setUp(self):
        self.enterContext(
            get_context().override_server_args(
                model_path="dummy", device="cpu", weight_cache_mode="off"
            )
        )
        self.enterContext(
            get_parallel().override(tp_size=1, pp_size=1, pp_rank=0, tp_rank=0)
        )
        self.enterContext(
            patch("sglang.srt.model_loader.loader.is_cuda_alike", return_value=False)
        )
        self.enterContext(
            patch.object(weight_updater, "get_available_gpu_memory", return_value=0)
        )
        self.enterContext(patch.object(weight_updater, "monkey_patch_torch_reductions"))
        self.shapes = _RequiredHeadModel().bfloat16().state_dict()
        self.original = self._state(backbone=1, weight=10, bias=11)
        self.replacement = self._state(backbone=2, weight=20, bias=21)
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.served_path = self._save("served", self.original, "pytorch_model.bin")

    def _state(self, backbone, weight, bias):
        values = {
            "model.embed_tokens.weight": backbone,
            "score.weight": weight,
            "score.bias": bias,
        }
        return {
            name: torch.full_like(t, values[name]) for name, t in self.shapes.items()
        }

    def _save(self, name, state, file_name="model.safetensors"):
        directory = self.root / name
        directory.mkdir()
        if file_name.endswith(".safetensors"):
            save_file(state, str(directory / file_name))
        else:
            torch.save(state, directory / file_name)
        return str(directory)

    def _updater(self, model):
        return weight_updater.WeightUpdater(
            tp_rank=0,
            device="cpu",
            gpu_id=0,
            model_config=SimpleNamespace(
                dtype=torch.bfloat16,
                revision=None,
                model_path=self.served_path,
                quantization=None,
                hf_config=SimpleNamespace(),
            ),
            custom_weight_loaders={},
            get_model=lambda: model,
            update_model_fields=lambda model, **kwargs: None,
            recapture_cuda_graph=lambda: None,
            get_model_runner=lambda: self.fail("the update consulted the runner"),
        )

    def _loaded_model(self):
        model = _RequiredHeadModel().bfloat16().eval()
        DefaultModelLoader.load_weights_and_postprocess(
            model, self.original.items(), torch.device("cpu")
        )
        return model

    def _assert_weights(self, model, expected):
        for name, parameter in model.named_parameters():
            self.assertTrue(torch.equal(parameter, expected[name]), name)

    def test_replacement_without_the_head_changes_no_served_weight(self):
        online_bias = torch.full_like(self.original["score.bias"], 12)
        served = {**self.original, "score.bias": online_bias}
        for file_name, load_format in (
            ("model.safetensors", "safetensors"),
            ("pytorch_model.bin", "auto"),
        ):
            for missing in ("score.weight", "score.bias"):
                with self.subTest(load_format=load_format, missing=missing):
                    model = self._loaded_model()
                    updater = self._updater(model)
                    ok, message = updater.load_weights_from_distributed(
                        [("score.bias", online_bias.clone())]
                    )
                    self.assertTrue(ok, message)
                    path = self._save(
                        f"{load_format}-{missing}",
                        _without(self.replacement, missing),
                        file_name,
                    )
                    with patch.object(
                        DefaultModelLoader, "restore_weights_before_loading"
                    ) as restore:
                        ok, message = updater.update_weights_from_disk(
                            path, load_format
                        )
                    self.assertFalse(ok)
                    self.assertIn(missing, message)
                    restore.assert_not_called()
                    self.assertEqual(updater.model_config.model_path, self.served_path)
                    self._assert_weights(model, served)

    def test_replacement_commits_its_weights_path_and_config_together(self):
        select_loader = weight_updater.get_model_loader

        def select_fp8_loader(load_config, model_config):
            model_config.quantization = "fp8"
            return select_loader(load_config, model_config)

        complete = self._save("complete", self.replacement)
        incomplete = self._save("incomplete", _without(self.replacement, "score.bias"))
        for path, succeeds in ((incomplete, False), (complete, True)):
            with (
                self.subTest(succeeds=succeeds),
                patch.object(
                    weight_updater, "get_model_loader", side_effect=select_fp8_loader
                ),
            ):
                model = self._loaded_model()
                updater = self._updater(model)
                ok, message = updater.update_weights_from_disk(path, "auto")
                self.assertEqual(ok, succeeds, message)
                config = updater.model_config
                self.assertEqual(config.quantization, "fp8" if succeeds else None)
                self.assertEqual(
                    config.model_path, path if succeeds else self.served_path
                )
                self._assert_weights(
                    model, self.replacement if succeeds else self.original
                )


if __name__ == "__main__":
    unittest.main()
