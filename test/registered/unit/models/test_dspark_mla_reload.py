"""The Mistral-Large-4 DSpark draft reloads once the target's embedding and LM head are attached."""

import unittest

import torch
from torch import nn

from sglang.srt.models.dspark_mla import MistralDSparkMLADraftModel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _Draft(nn.Module):
    """Exercise the real checkpoint loader without constructing a decoder stack."""

    load_weights = MistralDSparkMLADraftModel.load_weights

    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 4, bias=False)
        self.layers = nn.ModuleList()


def _draft():
    return _Draft()


def _attach_target_modules(draft):
    draft.embed_tokens = nn.Embedding(8, 4)
    draft.lm_head = nn.Linear(4, 8, bias=False)


class TestMistralDSparkReload(CustomTestCase):
    def test_reload_after_the_target_modules_are_attached(self):
        draft = _draft()
        checkpoint = [("fc.weight", torch.randn(4, 4))]
        draft.load_weights(checkpoint)
        _attach_target_modules(draft)

        new_weight = torch.randn(4, 4)
        draft.load_weights([("fc.weight", new_weight)])

        self.assertTrue(torch.equal(draft.fc.weight, new_weight))

    def test_a_missing_draft_weight_still_raises(self):
        draft = _draft()
        _attach_target_modules(draft)
        with self.assertRaisesRegex(ValueError, r"missing weights: \['fc.weight'\]"):
            draft.load_weights([])


if __name__ == "__main__":
    unittest.main()
