import json
import os
import tempfile
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

import sglang.srt.model_loader.loader as loader_mod
from sglang.srt.configs.load_config import LoadConfig, LoadFormat
from sglang.srt.layers.quantization.fp8 import Fp8Config
from sglang.srt.model_loader.loader import DefaultModelLoader, ModelOptModelLoader
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


class _TrackingModule(torch.nn.Module):
    """Minimal module whose load_weights reports the parameters it wrote."""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 4)
        self.norm = torch.nn.LayerNorm(4)

    def load_weights(self, weights):
        loaded = set()
        params = dict(self.named_parameters())
        for name, tensor in weights:
            if name in params:
                params[name].data.copy_(tensor)
                loaded.add(name)
        return loaded


def _tracking_weights(*, drop=None):
    weights = [
        ("linear.weight", torch.randn(4, 4)),
        ("linear.bias", torch.randn(4)),
        ("norm.weight", torch.randn(4)),
        ("norm.bias", torch.randn(4)),
    ]
    return [(name, tensor) for name, tensor in weights if name != drop]


class TestDefaultModelLoader(CustomTestCase):
    def test_missing_weight_raises(self):
        """A checkpoint that never writes a parameter fails fast.

        Regression test for sglang#55882: dropping one tensor from a
        checkpoint used to load silently and serve corrupted output.
        """
        model = _TrackingModule()
        with patch.object(loader_mod, "is_cuda_alike", return_value=False):
            DefaultModelLoader.load_weights_and_postprocess(
                model,
                iter(_tracking_weights()),
                torch.device("cpu"),
            )

        model = _TrackingModule()
        with patch.object(loader_mod, "is_cuda_alike", return_value=False):
            with self.assertRaisesRegex(
                ValueError,
                "Following weights were not initialized from checkpoint: "
                r"\['linear\.bias'\]",
            ):
                DefaultModelLoader.load_weights_and_postprocess(
                    model,
                    iter(_tracking_weights(drop="linear.bias")),
                    torch.device("cpu"),
                )

    def test_track_weights_loading_skips_unverifiable_models(self):
        # load_weights returning None cannot be verified: no error.
        model = _TrackingModule()
        model.load_weights = lambda weights: list(weights) and None
        with patch.object(loader_mod, "is_cuda_alike", return_value=False):
            DefaultModelLoader.load_weights_only(
                model,
                iter(_tracking_weights(drop="linear.bias")),
                torch.device("cpu"),
            )

        # Quantized models are skipped by default: scale tensors are
        # remapped or synthesized after loading.
        model = _TrackingModule()
        model.quant_config = Fp8Config(is_checkpoint_fp8_serialized=True)
        with patch.object(loader_mod, "is_cuda_alike", return_value=False):
            DefaultModelLoader.load_weights_only(
                model,
                iter(_tracking_weights(drop="linear.bias")),
                torch.device("cpu"),
            )

        # A partial (filtered) reload must opt out explicitly.
        model = _TrackingModule()
        with patch.object(loader_mod, "is_cuda_alike", return_value=False):
            DefaultModelLoader.load_weights_only(
                model,
                iter(_tracking_weights(drop="linear.bias")),
                torch.device("cpu"),
                verify_weights=False,
            )

        # Names the loader reports that are not model parameters are
        # ignored instead of raising.
        model = _TrackingModule()
        model.load_weights = lambda weights: {"not.a.parameter"}
        with patch.object(loader_mod, "is_cuda_alike", return_value=False):
            with self.assertRaisesRegex(ValueError, "linear"):
                DefaultModelLoader.load_weights_only(
                    model,
                    iter(_tracking_weights()),
                    torch.device("cpu"),
                )

    def test_track_weights_loading_exempts_postprocess_scales(self):
        """Parameters owned by a real quant method that synthesizes
        scales after loading are treated as loaded."""
        model = _TrackingModule()
        model.norm.quant_method = SimpleNamespace(
            uses_meta_device=False,
            process_weights_after_loading=lambda module: None,
        )
        with patch.object(loader_mod, "is_cuda_alike", return_value=False):
            # norm.weight / norm.bias never come from the checkpoint, but
            # the quant method synthesizes them after loading.
            DefaultModelLoader.load_weights_only(
                model,
                iter(_tracking_weights(drop="norm.weight")),
                torch.device("cpu"),
            )

    def test_load_weights_only_precedes_postprocessing(self):
        events = []
        model = Mock()
        model.quant_config = None
        module = Mock()
        module.quant_method.process_weights_after_loading.side_effect = lambda _: (
            events.append("postprocess")
        )
        model.load_weights.side_effect = lambda _: events.append("load")
        model.named_modules.return_value = [("layer", module)]

        with (
            patch.object(loader_mod, "is_cuda_alike", return_value=False),
            patch.object(
                loader_mod,
                "device_loading_context",
                side_effect=lambda *_: nullcontext(),
            ),
        ):
            DefaultModelLoader.load_weights_and_postprocess(
                model,
                iter(()),
                torch.device("cpu"),
            )

        self.assertEqual(events, ["load", "postprocess"])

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

    def test_reload_requires_explicit_initial_load_marker(self):
        self.assertFalse(loader_mod.QuantizedRLModelLoader.is_reload_scenario(Mock()))
        model = torch.nn.Module()
        model.original_weights_rebuild_keys = set()
        model.recorded_loader = {}
        for marker in (None, False, 1, Mock()):
            with self.subTest(marker=marker):
                model.flash_rl_initial_load_complete = marker
                self.assertFalse(
                    loader_mod.QuantizedRLModelLoader.is_reload_scenario(model)
                )
        model.flash_rl_initial_load_complete = True
        self.assertTrue(loader_mod.QuantizedRLModelLoader.is_reload_scenario(model))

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
    def test_every_modelopt_quantization_selects_the_modelopt_loader(self):
        """A pre-quantized checkpoint under any ModelOpt quantization value must
        load through ModelOptModelLoader, not fall through to the default loader."""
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


if __name__ == "__main__":
    unittest.main()
