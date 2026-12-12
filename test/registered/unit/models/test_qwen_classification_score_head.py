"""Qwen2/Qwen3 sequence-classification score head: a checkpoint without
score.bias scores like HF (no bias), and one that ships score.bias is scored
with it."""

import unittest
from unittest.mock import patch

import torch
from transformers import Qwen2Config

from sglang.srt.model_loader.loader import _raise_on_missing_state_keys
from sglang.srt.models import qwen2_classification, qwen3_classification
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_HIDDEN, _LABELS = 8, 3
_CASES = (
    (qwen2_classification, "Qwen2ForSequenceClassification", "Qwen2Model"),
    (qwen3_classification, "Qwen3ForSequenceClassification", "Qwen3Model"),
)


def _build(module, cls_name, backbone_name):
    config = Qwen2Config(hidden_size=_HIDDEN, num_labels=_LABELS)
    # The backbone is irrelevant here and needs distributed state to build.
    with patch.object(module, backbone_name):
        return getattr(module, cls_name)(config)


class TestQwenClassificationScoreHead(CustomTestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.weight = torch.randn(_LABELS, _HIDDEN)
        self.bias = torch.tensor([10.0, -5.0, 3.0])
        self.hidden = torch.randn(4, _HIDDEN)

    def test_checkpoint_without_bias_scores_without_bias(self):
        """A bias-free checkpoint must not pick up a randomly initialized bias."""
        for case in _CASES:
            with self.subTest(cls=case[1]):
                model = _build(*case)
                model.load_weights([("score.weight", self.weight)])
                torch.testing.assert_close(
                    model.score(self.hidden), self.hidden @ self.weight.T
                )

    def test_checkpoint_bias_is_loaded_and_applied(self):
        """A checkpoint's trained score.bias must be applied, not rejected."""
        for case in _CASES:
            with self.subTest(cls=case[1]):
                model = _build(*case)
                model.load_weights(
                    [("score.weight", self.weight), ("score.bias", self.bias)]
                )
                torch.testing.assert_close(
                    model.score(self.hidden),
                    self.hidden @ self.weight.T + self.bias,
                )

    def test_snapshot_without_bias_still_loads(self):
        """Snapshots saved while the head was bias-free must keep loading by
        state-dict key, and only score.bias may be absent."""
        for case in _CASES:
            with self.subTest(cls=case[1]):
                model = _build(*case)
                _raise_on_missing_state_keys(model, {"score.bias": model.score.bias})
                with self.assertRaisesRegex(ValueError, "score.weight"):
                    _raise_on_missing_state_keys(
                        model,
                        {
                            "score.bias": model.score.bias,
                            "score.weight": model.score.weight,
                        },
                    )


if __name__ == "__main__":
    unittest.main()
