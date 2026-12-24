"""Llama 4 checkpoint validation and incremental weight updates."""

import unittest
from types import SimpleNamespace

import torch
from torch import nn

from sglang.srt.model_loader.loader import _load_validated_weights
from sglang.srt.models.mllama4 import Llama4ForConditionalGeneration
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _TinyLlama4(Llama4ForConditionalGeneration):
    def __init__(self):
        nn.Module.__init__(self)
        self.config = SimpleNamespace(num_local_experts=0)
        self.has_vision = self.has_vision_weights = True
        self.vision_model = nn.Linear(2, 2, bias=False)
        self.multi_modal_projector = nn.Linear(2, 2, bias=False)
        self.language_model = nn.Linear(2, 2, bias=False)


class TestLlama4VisionLoading(CustomTestCase):
    def test_partial_update_preserves_vision(self):
        model = _TinyLlama4()
        tower, projector = model.vision_model, model.multi_modal_projector
        weights = [(n, torch.ones_like(p)) for n, p in model.named_parameters()]
        _load_validated_weights(model, weights)

        model.load_weights([("language_model.weight", torch.zeros(2, 2))])
        self.assertTrue(model.has_vision)
        self.assertIs(model.vision_model, tower)
        self.assertIs(model.multi_modal_projector, projector)

        update = torch.full((2, 2), 3.0)
        model.load_weights([("vision_model.weight", update)])
        torch.testing.assert_close(tower.weight, update)

    def test_full_text_only_checkpoint_disables_vision(self):
        model = _TinyLlama4()
        _load_validated_weights(model, [("language_model.weight", torch.ones(2, 2))])
        self.assertFalse(model.has_vision)
        self.assertIsNone(model.vision_model)
        self.assertIsNone(model.multi_modal_projector)


if __name__ == "__main__":
    unittest.main()
