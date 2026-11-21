"""Check Beam residual taps across ordinary and fused execution."""

import unittest
from itertools import product
from types import SimpleNamespace

import torch

from sglang.srt.models.beam import BeamModel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class AddLayer(torch.nn.Module):
    def __init__(self, amount):
        super().__init__()
        self.amount = amount
        self.input_layernorm = torch.nn.Linear(1, 1, bias=False)
        self.input_layernorm.weight.data.fill_(1)

    def forward(self, positions, hidden, batch, ssmax_scale):
        return hidden + self.amount

    def forward_fused(
        self,
        positions,
        normed,
        residual,
        batch,
        next_weight,
        ssmax_scale,
        attention_beam_ar_comm=None,
        attention_flashinfer_ar=None,
        mlp_beam_ar_topk_comm=None,
        mlp_beam_ar_comm=None,
        mlp_flashinfer_ar=None,
    ):
        hidden = self.forward(positions, residual, batch, ssmax_scale)
        return hidden * next_weight, hidden


def stub_beam_model(layers, norm, layers_to_capture):
    model = BeamModel.__new__(BeamModel)
    torch.nn.Module.__init__(model)
    model.pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
    model.embed_tokens = torch.nn.Identity()
    model.layers = torch.nn.ModuleList(layers)
    model.norm = norm
    model.start_layer, model.end_layer = 0, len(layers)
    model.layers_to_capture = layers_to_capture
    model.aux_hidden_state_consumer = None
    model.has_full_attention = False
    model._flashinfer_ar_tokens = None
    model._flashinfer_ar = None
    model._mlp_has_single_tp_sum = True
    return model


class TestBeamActivationMonitors(CustomTestCase):
    def test_ordinary_and_fused_taps_read_the_same_residuals(self):
        norm = torch.nn.Linear(1, 1, bias=False)
        norm.weight.data.fill_(10)
        model = stub_beam_model([AddLayer(1), AddLayer(2), AddLayer(3)], norm, ())
        model.layers[0].input_layernorm.weight.data.fill_(7)
        expected_ids = [0, 1, 2, 3]
        for fused, draft_layers in product((False, True), ((), (0, 2))):
            with self.subTest(fused=fused, draft_layers=draft_layers):
                taps, scores = {}, []

                def on_tap(tap_id, hidden):
                    taps[tap_id] = hidden.clone()

                def run(rows):
                    self.assertEqual(rows, 2)
                    self.assertEqual(list(taps), expected_ids)
                    scores.append(
                        sum(10**i * value for i, value in enumerate(taps.values()))
                    )

                model.aux_hidden_state_consumer = SimpleNamespace(
                    capture_layers=expected_ids, capture=on_tap, finish=run
                )
                model.fuse_layers = fused
                model.layers_to_capture = draft_layers
                hidden = model(torch.tensor([[0.0], [2.0]]), torch.arange(2), None)
                if draft_layers:
                    hidden, draft = hidden
                    self.assertEqual(len(draft), len(draft_layers))
                    for value, layer in zip(draft, draft_layers, strict=True):
                        torch.testing.assert_close(value, taps[layer + 1])
                for tap_id, offset in zip(expected_ids, (0, 1, 3, 6), strict=True):
                    torch.testing.assert_close(
                        taps[tap_id], torch.tensor([[0.0], [2.0]]) + offset
                    )
                self.assertEqual(len(scores), 1)
                torch.testing.assert_close(
                    scores[0], torch.tensor([[6310.0], [8532.0]])
                )
                torch.testing.assert_close(hidden, torch.tensor([[60.0], [80.0]]))


if __name__ == "__main__":
    unittest.main()
