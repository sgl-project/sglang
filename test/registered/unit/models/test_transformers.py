"""Unit tests for the Transformers backend, no model loading."""

import unittest
from types import SimpleNamespace

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.models.transformers import (  # noqa: E402
    can_enable_torch_compile,
    sglang_flash_attention_forward,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _config(rope_parameters):
    return SimpleNamespace(rope_scaling=None, rope_parameters=rope_parameters)


class TestTransformersAttention(CustomTestCase):
    def test_softcap_is_forwarded_and_cleared_on_reuse(self):
        observed = []

        def forward(q, k, v, forward_batch):
            observed.append((attn.scaling, attn.logit_cap))
            return q

        attn = SimpleNamespace(forward=forward, logit_cap=0.0)
        qkv = torch.ones(1, 1, 2, 4)
        for kwargs in ({"softcap": 50.0}, {"softcap": None}, {"softcap": 8.0}, {}):
            sglang_flash_attention_forward(
                SimpleNamespace(layer_idx=0),
                qkv,
                qkv,
                qkv,
                attention_mask=None,
                scaling=0.5,
                attention_instances={0: attn},
                **kwargs,
            )

        self.assertEqual(observed, [(0.5, 50.0), (0.5, 0.0), (0.5, 8.0), (0.5, 0.0)])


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


if __name__ == "__main__":
    unittest.main()
