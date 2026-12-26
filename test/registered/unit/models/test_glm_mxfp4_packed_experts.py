"""compressed-tensors stores MXFP4 experts as ``weight_packed``; the GLM and
MiniCPM5 loaders must write them into the ``weight`` parameters of
``Mxfp4MoEMethod`` (IteraCompute/MiniCPM5-15B-A2.5B-MXFP4,
IteraCompute/GLM-4.5-Air-MXFP4, IteraCompute/GLM-4.6V-MXFP4)."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.models.glm4_moe import Glm4MoeForCausalLM
from sglang.srt.models.glm4v_moe import Glm4vMoeForConditionalGeneration
from sglang.srt.models.minicpm5 import MiniCPM5ForCausalLM
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

EXPERTS = "model.layers.1.mlp.experts"
SHARDS = {
    "gate_proj": ("w13", "w1"),
    "down_proj": ("w2", "w2"),
    "up_proj": ("w13", "w3"),
}


class _RecordingParam:
    def __init__(self, registered_name, calls):
        self.registered_name = registered_name
        self.calls = calls

    def weight_loader(self, param, loaded_weight, name, shard_id, expert_id):
        self.calls.append((self.registered_name, name, shard_id, expert_id))


def _load(model_cls, registered_suffixes):
    """Run the real ``load_weights`` on one packed expert and return the writes."""
    calls = []
    params = {
        f"{EXPERTS}.{w}_{suffix}": _RecordingParam(f"{EXPERTS}.{w}_{suffix}", calls)
        for w in ("w13", "w2")
        for suffix in registered_suffixes
    }
    model = SimpleNamespace(
        config=SimpleNamespace(n_routed_experts=2, num_hidden_layers=2),
        num_fused_shared_experts=0,
        visual=None,
        named_parameters=params.items,
    )
    weights = [
        (f"{EXPERTS}.1.{proj}.{suffix}", torch.zeros(1, dtype=torch.uint8))
        for proj in SHARDS
        for suffix in ("weight_packed", "weight_scale")
    ]
    model_cls.load_weights(model, weights)
    return calls


class TestGlmMxfp4PackedExperts(CustomTestCase):
    def _check(self, registered_weight):
        expected = [
            (f"{EXPERTS}.{param}_{suffix}",) * 2 + (shard_id, 1)
            for param, shard_id in SHARDS.values()
            for suffix in (registered_weight, "weight_scale")
        ]
        for model_cls in (
            Glm4MoeForCausalLM,
            Glm4vMoeForConditionalGeneration,
            MiniCPM5ForCausalLM,
        ):
            with self.subTest(model=model_cls.__name__):
                calls = _load(model_cls, (registered_weight, "weight_scale"))
                self.assertEqual(calls, expected)

    def test_mxfp4_method_registers_weight(self):
        self._check("weight")

    def test_method_that_keeps_weight_packed(self):
        self._check("weight_packed")


if __name__ == "__main__":
    unittest.main()
