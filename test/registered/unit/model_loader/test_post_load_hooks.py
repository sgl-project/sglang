# SPDX-License-Identifier: Apache-2.0
"""CPU coverage for the opt-in model-level weight loading contract."""

from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from sglang.srt import model_loader
from sglang.srt.model_loader import loader
from sglang.srt.model_loader.post_load import TwoPhaseWeightLoading
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _Projection(nn.Module, TwoPhaseWeightLoading):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(2, 3), requires_grad=False)
        self.register_buffer("packed", None, persistent=False)
        self.events = []

    def begin_full_weight_load(self):
        self.events.append("begin")

    def load_weights(self, weights):
        self.events.append("load")
        self.weight.copy_(dict(weights)["weight"])

    def validate_loaded_weights(self):
        self.events.append("verify")
        if not self.weight.isfinite().all():
            raise ValueError("invalid projection")

    def transform_weights(self):
        self.events.append("transform")
        self.packed = self.weight.T.contiguous()

    def bind_runtime(self):
        self.events.append("bind")
        self.first_row = self.packed[0]


class TestPostLoadHooks(CustomTestCase):
    def test_raw_transform_precedes_packing_and_binding_follows_placement(self):
        model = _Projection()
        weight = torch.arange(6.0).view(2, 3)

        def repack(layer):
            layer.events.append("quant")
            layer.weight.zero_()

        model.quant_method = SimpleNamespace(process_weights_after_loading=repack)
        loader.DefaultModelLoader.load_weights_and_postprocess(
            model, [("weight", weight)], torch.device("cpu")
        )
        self.assertEqual(
            model.events, ["begin", "load", "verify", "transform", "quant"]
        )
        torch.testing.assert_close(model.packed, weight.T)
        self.assertNotIn("packed", model.state_dict())
        self.assertIs(dict(model.named_buffers())["packed"], model.packed)

        # A placement provider replaces storage before the serving process binds.
        model.packed = model.packed.clone()
        model.bind_runtime()
        self.assertEqual(model.first_row.data_ptr(), model.packed.data_ptr())
        self.assertEqual(model.events.count("bind"), 1)

    def test_validation_failure_prevents_transform(self):
        model = _Projection()
        with self.assertRaisesRegex(ValueError, "invalid projection"):
            loader._load_validated_weights(
                model, [("weight", torch.full((2, 3), float("nan")))]
            )
        self.assertEqual(model.events, ["begin", "load", "verify"])
        self.assertIsNone(model.packed)

    def test_partial_load_fails_before_ingestion(self):
        model = _Projection()
        with self.assertRaisesRegex(ValueError, "full checkpoint"):
            loader._load_validated_weights(model, [], validate_complete=False)
        self.assertEqual(model.events, [])

    def test_legacy_model_owns_its_tail(self):
        class Legacy(nn.Module):
            def load_weights(self, weights):
                self.post_load_weights()

            def post_load_weights(self):
                calls.append("legacy")

            def transform_weights(self):
                raise AssertionError("name collision")

            def bind_runtime(self):
                raise AssertionError("name collision")

        calls = []
        model = Legacy()
        loader._load_validated_weights(model, [])
        self.assertIs(self._serve(model), model)
        self.assertEqual(calls, ["legacy"])

    def _serve(self, model):
        with (
            patch.object(loader, "resolve_model_shared_experts"),
            patch.object(model_loader, "get_model_loader") as get_loader,
            patch("sglang.srt.runtime_context.get_model"),
        ):
            get_loader.return_value.load_model.return_value = model
            return model_loader.get_model(
                model_config=object(), load_config=object(), device_config=object()
            )

    def test_get_model_binds_a_loaded_model_without_transform(self):
        model = _Projection()
        model.packed = torch.ones(3, 2)
        self.assertIs(self._serve(model), model)
        self.assertEqual(model.events, ["bind"])
