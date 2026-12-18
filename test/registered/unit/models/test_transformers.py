"""Unit tests for the Transformers backend's torch.compile check, no model loading."""

import unittest
from types import SimpleNamespace

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.models.transformers import (  # noqa: E402
    SequenceClassificationMixin,
    can_enable_torch_compile,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _config(rope_parameters):
    return SimpleNamespace(rope_scaling=None, rope_parameters=rope_parameters)


class TestCanEnableTorchCompile(CustomTestCase):
    def test_dynamic_rope_layer_after_rope_free_layer_disables_compile(self):
        """A dynamic RoPE layer disables torch.compile wherever it sits among the layer types."""
        config = _config(
            {"full_attention": None, "sliding_attention": {"rope_type": "dynamic"}}
        )
        self.assertFalse(can_enable_torch_compile(config))

    def test_rope_free_layer_types_keep_compile(self):
        """Layer types without RoPE (None) neither crash the check nor disable torch.compile."""
        config = _config(
            {"full_attention": None, "sliding_attention": {"rope_type": "default"}}
        )
        self.assertTrue(can_enable_torch_compile(config))

    def test_flat_dynamic_rope_disables_compile(self):
        config = _config({"rope_type": "dynamic", "rope_theta": 10000.0, "factor": 2.0})
        self.assertFalse(can_enable_torch_compile(config))


class _StubBase:
    def __init__(self, *args, **kwargs):
        self.config = SimpleNamespace(num_labels=1, pooling_type="LAST")
        self.text_config = SimpleNamespace(hidden_size=8, num_labels=1)
        self.ignore_unexpected_prefixes = ["classifier.", "score."]
        self.pp_group = SimpleNamespace(is_last_rank=True)


class _StubClassifier(SequenceClassificationMixin, _StubBase):
    pass


class TestSequenceClassificationMixin(CustomTestCase):
    def test_builds_head_and_keeps_its_weights(self):
        model = _StubClassifier()
        self.assertEqual(model.classifier.weight.shape, (1, 8))
        self.assertFalse(model.pooler.normalize)
        self.assertNotIn("classifier.", model.ignore_unexpected_prefixes)
        self.assertNotIn("score.", model.ignore_unexpected_prefixes)
        self.assertIn("lm_head.", model.ignore_unexpected_prefixes)


if __name__ == "__main__":
    unittest.main()
