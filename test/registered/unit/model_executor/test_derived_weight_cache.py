"""Online updates must reject model-owned derived buffers before writing."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.model_executor.model_runner_components.weight_updater import (
    WeightUpdater,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=9, suite="base-a-test-cpu")


class TestDerivedWeightCache(unittest.TestCase):
    def test_nested_model_cache_rejects_updates(self):
        model = torch.nn.Sequential(
            torch.nn.Linear(2, 2, bias=False, device="cpu"),
            torch.nn.Sequential(torch.nn.Module()),
        )
        model[1][0]._derived_weight_cache_error = "derived scales require restart"
        original = model[0].weight.detach().clone()
        updater = WeightUpdater(
            tp_rank=0,
            device="cpu",
            gpu_id=0,
            model_config=None,
            custom_weight_loaders={},
            get_model=lambda: model,
            update_model_fields=lambda *args, **kwargs: None,
            recapture_cuda_graph=lambda: None,
            get_model_runner=lambda: None,
        )
        with patch(
            "sglang.srt.model_executor.model_runner_components.weight_updater.get_model",
            return_value=SimpleNamespace(weight_cache_mode="off"),
        ):
            self.assertEqual(
                updater.update_weights_from_tensor(
                    [("0.weight", torch.zeros_like(original))], load_format="direct"
                ),
                (False, "derived scales require restart"),
            )
        self.assertTrue(torch.equal(model[0].weight, original))

    def test_dflash_token_map_rejects_updates_on_every_stage(self):
        """A stage without the draft (earlier pipeline stages) must reject too."""
        from sglang.srt.model_executor.model_runner_components import weight_updater

        model = torch.nn.Sequential(torch.nn.Linear(2, 2, bias=False, device="cpu"))
        original = model[0].weight.detach().clone()
        updater = WeightUpdater(
            tp_rank=0,
            device="cpu",
            gpu_id=0,
            model_config=None,
            custom_weight_loaders={},
            get_model=lambda: model,
            update_model_fields=lambda *args, **kwargs: None,
            recapture_cuda_graph=lambda: None,
            get_model_runner=lambda: None,
        )
        context = SimpleNamespace(is_config_namespace_published=lambda name: True)
        for algorithm, token_map, rejected in (
            ("DFLASH", "map.pt", True),
            ("DFLASH", None, False),
            ("EAGLE", "map.pt", False),
        ):
            spec = SimpleNamespace(
                speculative_algorithm=algorithm, speculative_token_map=token_map
            )
            with (
                self.subTest(algorithm=algorithm, token_map=token_map),
                patch.object(weight_updater, "get_context", return_value=context),
                patch.object(weight_updater, "get_spec", return_value=spec),
            ):
                error = weight_updater._dflash_token_map_update_error()
                self.assertEqual(error is not None, rejected)
                if rejected:
                    with patch.object(
                        weight_updater,
                        "get_model",
                        return_value=SimpleNamespace(weight_cache_mode="off"),
                    ):
                        ok, message = updater.update_weights_from_tensor(
                            [("0.weight", torch.zeros_like(original))],
                            load_format="direct",
                        )
                    self.assertFalse(ok)
                    self.assertIn("--speculative-token-map", message)
        self.assertTrue(torch.equal(model[0].weight, original))

    def test_direct_update_error_only_blocks_the_direct_format(self):
        model = torch.nn.Sequential(torch.nn.Module())
        model[0]._direct_weight_update_error = "no direct"
        loaded = []
        model.load_weights = loaded.append
        stub = SimpleNamespace(
            get_model=lambda: model,
            device="cpu",
            custom_weight_loaders={},
            _assert_weight_cache_inactive=lambda _: None,
        )
        update = WeightUpdater.update_weights_from_tensor
        self.assertEqual(update(stub, [], load_format="direct"), (False, "no direct"))
        with get_parallel().override(tp_rank=0):
            self.assertTrue(update(stub, [], load_format=None)[0])
        self.assertEqual(loaded, [[]])


if __name__ == "__main__":
    unittest.main()
